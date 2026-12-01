import json
import tempfile
import unittest
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock, call, patch
from zipfile import BadZipFile

import numpy as np

from minifreak_lab.match_features import PhraseFeatures, distance, measure, read_wav
from minifreak_lab.match_midi import MidiPhrase
from minifreak_lab.match_render import (
    EffectSlot,
    MiniFreakRenderer,
    OscillatorEngine,
    OscillatorSlot,
    PatchInspection,
    RawParameter,
    RenderConfig,
    RenderedPhrase,
    SilentRenderError,
    write_raw_wav,
)
from minifreak_lab.matcher import (
    TUNING_RADII,
    CachedRender,
    Candidate,
    RenderCache,
    _search,
    _verify,
    blind_comparison,
    match,
)

RATE = 48000


class MatchFeaturesTest(unittest.TestCase):
    def test_short_fractional_tail_has_finite_features(self) -> None:
        audio = np.full((2, 4800), 0.25, dtype=np.float32)
        features = measure(audio, RATE, ((0.015, 0.099),))
        self.assertTrue(np.isfinite(features.tails).all())
        self.assertEqual(distance(features, features)["score"], 0.0)

    def test_level_does_not_dominate_and_stereo_is_conditional(self) -> None:
        seconds = np.arange(RATE) / RATE
        wave = 0.15 * np.sin(2 * np.pi * 357 * seconds)
        source = np.vstack((wave, wave))
        spans = ((0.05, 0.55),)
        reference = measure(source, RATE, spans)
        self.assertLess(distance(reference, measure(source / 4, RATE, spans))["score"], 1e-7)
        flipped = measure(np.vstack((wave, -wave)), RATE, spans)
        self.assertGreater(distance(reference, flipped)["components"]["stereo"], 0.4)
        mono = measure(wave, RATE, spans)
        self.assertNotIn("stereo", distance(reference, mono)["components"])


class OscillatorSearchTest(unittest.TestCase):
    def setUp(self) -> None:
        self.cache = Mock(spec=RenderCache)
        timeline = np.arange(RATE // 8) / RATE
        spans = ((0.01, 0.06),)
        self.reference = measure(0.2 * np.sin(2 * np.pi * 360 * timeline), RATE, spans)
        self.quiet = measure(0.1 * np.sin(2 * np.pi * 360 * timeline), RATE, spans)
        self.silent = measure(np.zeros_like(timeline), RATE, spans)
        self.changed = measure(0.2 * np.sin(2 * np.pi * 440 * timeline), RATE, spans)
        artifacts = CachedRender("test", Path("render.wav"), Path("source"), {}, False, 0)
        self.baseline = Candidate(artifacts, self.reference, {"score": 0.5})
        parameters = {name: RawParameter(name, name, 0.5) for name in TUNING_RADII}
        wet, time = (RawParameter(name, name, 0.5) for name in ("FX1_Param1", "FX1_Param2"))
        parameters.update({control.name: control for control in (wet, time)})
        slots = []
        raw = {name: param.value for name, param in parameters.items()}
        for number, engine_count in ((1, 24), (2, 22)):
            prefix = f"Osc{number}_"
            engine_name = prefix + "Type"
            engines = tuple(
                OscillatorEngine(index, f"Test Engine {index}", index / engine_count, "source")
                for index in range(engine_count)
            )
            coarse = RawParameter(prefix + "CoarseTune", "Coarse", 0.5)
            fine = RawParameter(prefix + "FineTune", "Fine", 0.5)
            level = RawParameter(prefix + "Volume", "Volume", 0.7 if number == 1 else 0.0)
            coarse_values = tuple((semitone, 0.5 + semitone / 96) for semitone in range(-48, 49))
            slots.append(
                OscillatorSlot(
                    number,
                    engine_name,
                    engines[0],
                    engines,
                    coarse,
                    fine,
                    level,
                    coarse_values,
                    (),
                    (),
                    number == 1,
                )
            )
            raw[engine_name] = engines[0].value
            raw.update({control.name: control.value for control in (coarse, fine, level)})
        self.inspection = PatchInspection(
            "Test",
            raw,
            parameters,
            (EffectSlot(1, True, "Test", None, None, wet, time),),
            (),
            tuple(slots),
        )

    def evaluate(
        self,
        cache: RenderCache,
        source: Path,
        edits: Mapping[str, float],
        reference: PhraseFeatures,
    ) -> Candidate:
        if edits.get("Osc1_Type") == 1 / 24:
            raise RuntimeError("Parameter readback mismatch")
        if edits.get("Osc1_Type") == 2 / 24:
            return self.baseline
        if edits.get("Osc1_Type") == 3 / 24:
            return replace(self.baseline, features=self.quiet, score={"score": 0.2})
        score = 0.3 if edits.get("Osc2_Type") == 21 / 22 else 0.6
        return replace(self.baseline, features=self.changed, score={"score": score})

    def test_24_trials_cover_both_oscillators_and_continuous_controls(self) -> None:
        with patch("minifreak_lab.matcher._evaluate", side_effect=self.evaluate):
            best, edits, report = _search(
                self.cache, self.baseline, self.inspection, self.reference, 24
            )
        self.assertEqual(report["attempted_trials"], 24)
        self.assertEqual(best.score["score"], 0.3)
        self.assertEqual(edits, {"Osc2_Type": 21 / 22, "Osc2_Volume": 0.45})
        self.assertEqual(report["untested_parameters"], [])
        for slot in (1, 2):
            counts = report["oscillator_domains"][str(slot)]
            self.assertGreaterEqual(len(counts["engines_attempted"]), 2)
            self.assertGreater(len(counts["engines_untested"]), 0)
            key = f"Osc{slot}_CoarseTune"
            pitch = [row["edits"][key] for row in report["trials"] if row.get("parameter") == key]
            self.assertIn(0.375, pitch)
            self.assertIn(0.625, pitch)

    def test_96_trials_cover_engine_choices_and_keep_unusable_trials(self) -> None:
        ranked = replace(
            self.inspection,
            oscillators=(
                replace(
                    self.inspection.oscillators[0], engine=self.inspection.oscillators[0].engines[7]
                ),
            ),
        )
        with patch("minifreak_lab.matcher._evaluate", side_effect=self.evaluate):
            _, _, report = _search(
                self.cache, self.baseline, self.inspection, self.reference, 96, factory=(ranked,)
            )
        first = next(row for row in report["trials"] if row["kind"] == "oscillator_engine")
        self.assertEqual((first["engine"], first["factory_rank"]), ("Test Engine 7", 1))
        self.assertLessEqual(report["attempted_trials"], 96)
        for slot in ("1", "2"):
            self.assertEqual(report["oscillator_domains"][slot]["engines_untested"], [])
        rejected = report["oscillator_domains"]["1"]["engines_without_usable_score"]
        self.assertEqual(
            rejected,
            {
                "Test Engine 1": "failed",
                "Test Engine 2": "no_measurable_change",
                "Test Engine 3": "level_only",
            },
        )

    def test_processor_pitch_adds_wet_and_input_when_both_are_zero(self) -> None:
        one, two = self.inspection.oscillators
        wet_processor = replace(two.engine, role="processor")
        muted_one = replace(one, level=replace(one.level, value=0))
        inspection = replace(
            self.inspection,
            raw_values={**self.inspection.raw_values, one.level.name: 0.0},
            oscillators=(
                muted_one,
                replace(two, engine=wet_processor, engines=(wet_processor, *two.engines[1:])),
            ),
        )
        worse = replace(self.baseline, features=self.changed, score={"score": 0.6})
        with patch("minifreak_lab.matcher._evaluate", return_value=worse):
            _, _, report = _search(self.cache, self.baseline, inspection, self.reference, 24)
        pitch = next(
            row
            for row in report["trials"]
            if row["kind"] == "oscillator_coarse" and row["slot"] == 2
        )
        self.assertEqual(pitch["pitch_activation"], {"Osc1_Volume": 0.45, "Osc2_Volume": 0.45})
        self.assertEqual(pitch["edits"], {**pitch["pitch_activation"], "Osc2_CoarseTune": 0.375})

    def test_silent_aligned_fx_mute_is_still_usable_as_a_probe(self) -> None:
        clipped_away = replace(self.baseline, features=self.silent, score={"score": None})
        with patch("minifreak_lab.matcher._evaluate", return_value=clipped_away):
            _, _, report = _search(
                self.cache, self.baseline, self.inspection, self.reference, 1, "filter"
            )
        self.assertEqual(report["prominent_effect"]["distance_from_a"], 1.0)

    def test_filter_mode_preserves_baseline_when_edits_score_worse(self) -> None:
        with patch("minifreak_lab.matcher._evaluate", side_effect=self.evaluate):
            best, edits, report = _search(
                self.cache, self.baseline, self.inspection, self.reference, 24, "filter"
            )
        self.assertIs(best, self.baseline)
        self.assertEqual(edits, {})
        self.assertEqual(report["mode"], "filter")
        self.assertTrue(all("oscillator" not in row["kind"] for row in report["trials"]))


class ReloadValidationTest(unittest.TestCase):
    @staticmethod
    def take(offset: float = 0.0, gain: float = 1.0, frequency: int = 360) -> RenderedPhrase:
        signal = 0.2 * np.sin(2 * np.pi * frequency * np.arange(RATE // 8) / RATE)
        signal[0] = 0.3 + offset
        audio = (np.stack((signal, signal)) * gain).astype(np.float32)
        return RenderedPhrase(
            audio, RATE, b"preset", {"Vcf_Cutoff": 0.5, "Macro4_TotalValue1": 0.1}, "test"
        )

    def verify(
        self,
        before: list[RenderedPhrase | Exception],
        after: list[RenderedPhrase | Exception],
    ) -> dict[str, Any]:
        with (
            tempfile.TemporaryDirectory() as temp,
            patch("minifreak_lab.matcher.MiniFreakRenderer") as renderer_type,
        ):
            root = Path(temp)
            target, midi, source = (root / name for name in ("target.wav", "notes.mid", "A.native"))
            midi.write_bytes(b"midi")
            source.write_bytes(b"source")
            phrase = MidiPhrase((), ((0.01, 0.06),), 0.08)
            renderer = renderer_type.return_value.__enter__.return_value
            renderer.plugin_identity = "test VST"
            renderer.plugin_version = "test"
            renderer.midi_info = phrase
            renderer.inspect.return_value = PatchInspection("Test", {}, {}, (), ())
            write_raw_wav(target, self.take().audio, RATE)
            renderer.render_candidate.side_effect = before[:1] + before[1:] * 2
            renderer.render.side_effect = after * 2
            output = root / "out"
            match(
                target,
                midi,
                output,
                root / "cache",
                presets=(str(source),),
                tail_seconds=0.045,
                max_trials=0,
            )
            report = json.loads((output / "manifest.json").read_text())
            self.assertIn(report["status"], ("partial_shortlist", "reload_validation_failed"))
            verification: dict[str, Any] = report["A"]
            return verification

    def verify_distances(
        self, before: tuple[float, float, float], after: tuple[float, float, float]
    ) -> dict[str, Any]:
        with patch("minifreak_lab.matcher.distance") as fake_distance:
            fake_distance.side_effect = lambda a, b: {"score": abs(a.peak - b.peak)}
            return self.verify([self.take(i) for i in before], [self.take(i) for i in after])

    def test_noisy_unchanged_preset_passes(self) -> None:
        report = self.verify_distances((0.007, 0.001, 0.002), (0.0015, 0.002, 0.0025))
        self.assertTrue(report["reload_validation_passed"])
        self.assertAlmostEqual(report["reload_distance_limit"], 0.0075, places=6)
        self.assertAlmostEqual(report["pre_save_reload_distance_median"], 0.001, places=6)
        self.assertAlmostEqual(report["fresh_reloads"][0]["pre_save_distance"]["score"], 0.0055)
        np.testing.assert_allclose(
            report["pre_save_repeat_pairwise_distances"], (0.006, 0.005, 0.001), atol=1e-7
        )

    def test_real_timbre_change_exceeds_stable_and_noisy_variation(self) -> None:
        for before, after in (
            ((360, 360, 360), (560, 560, 560)),
            ((358, 360, 362), (558, 560, 562)),
        ):
            with self.subTest(before=before, after=after):
                report = self.verify(
                    [self.take(frequency=frequency) for frequency in before],
                    [self.take(frequency=frequency) for frequency in after],
                )
                self.assertTrue(report["reload_rms_validation_passed"])
                self.assertFalse(report["reload_validation_passed"])
                self.assertGreater(
                    report["pre_save_reload_distance_median"], report["reload_distance_limit"]
                )

    def test_outliers_on_each_side_do_not_decide_the_timbre_result(self) -> None:
        report = self.verify_distances((0.013, 0.001, 0.001), (-0.011, 0.002, 0.002))
        self.assertTrue(report["reload_validation_passed"])
        self.assertAlmostEqual(report["pre_save_reload_distance_median"], 0.011, places=6)
        self.assertGreater(
            report["fresh_reloads"][0]["pre_save_distance"]["score"],
            report["reload_distance_limit"],
        )

    def test_extra_and_reload_takes_must_each_pass_all_checks(self) -> None:
        take = self.take()
        for failed, diagnostic, expected in (
            (RuntimeError("test failure"), "error", "test failure"),
            (BadZipFile("damaged source"), "error", "damaged source"),
            (SilentRenderError(), "status", "silence"),
            (replace(take, audio=np.zeros_like(take.audio)), "audio", {"status": "silence"}),
            (replace(take, audio=take.audio * 4), "audio", {"clipping_or_full_scale": True}),
            (replace(take, audio=take.audio[:, :-2]), "error", "comparison timeline"),
            (
                replace(take, raw_readback={**take.raw_readback, "Vcf_Cutoff": 0.501}),
                "state_mismatches",
                "Vcf_Cutoff",
            ),
            (replace(take, raw_readback={}), "state_mismatches", "Vcf_Cutoff"),
            (
                replace(take, raw_readback={**take.raw_readback, "__Macro1": 0.25}),
                "state_mismatches",
                "__Macro1",
            ),
            (
                replace(take, raw_readback={**take.raw_readback, "Macro4_TotalValue1": 0.2}),
                "state_mismatches",
                "Macro4_TotalValue1",
            ),
        ):
            for group in ("pre_save_repeats", "fresh_reloads"):
                with self.subTest(group=group, condition=expected):
                    before: list[RenderedPhrase | Exception] = [take, take, take]
                    after: list[RenderedPhrase | Exception] = [take, take, take]
                    if group == "pre_save_repeats":
                        before[1] = failed
                    else:
                        after[0] = failed
                    report = self.verify(before, after)
                    self.assertFalse(report["reload_validation_passed"])
                    self.assertEqual(len(report["pre_save_repeats"]), 2)
                    self.assertEqual(len(report["fresh_reloads"]), 3)
                    value = report[group][0][diagnostic]
                    if isinstance(expected, dict):
                        self.assertEqual({key: value[key] for key in expected}, expected)
                    else:
                        self.assertIn(expected, value)

    def test_one_frame_alignment_and_saved_value_tolerance_are_preserved(self) -> None:
        take = self.take()
        shorter = replace(take, audio=take.audio[:, :-1])
        longer = replace(take, audio=np.pad(take.audio, ((0, 0), (0, 1))))
        close = replace(take, raw_readback={**take.raw_readback, "Vcf_Cutoff": 0.5001})
        report = self.verify([take, shorter, close], [longer, take, close])
        self.assertTrue(report["reload_validation_passed"])

    def test_rms_uses_pre_save_center_and_detects_diff_in_noisy_preset(self) -> None:
        for before, after, passed in (
            ((1.0, 1.05, 1.05), (1.07, 1.07, 1.07), True),
            ((0.98, 1.01, 1.02), (0.75, 0.78, 0.79), False),
        ):
            with self.subTest(before=before, after=after):
                report = self.verify(
                    [self.take(gain=gain) for gain in before],
                    [self.take(gain=gain) for gain in after],
                )
                self.assertEqual(report["reload_rms_validation_passed"], passed)
                self.assertEqual(report["reload_validation_passed"], passed)
                self.assertAlmostEqual(
                    report["reload_rms_db_difference_range"][0],
                    20 * np.log10(min(after) / before[0]),
                    places=5,
                )


class MatchArtifactsTest(unittest.TestCase):
    def test_cache_reopens_and_recovers_a_partial_entry(self) -> None:
        config = RenderConfig()
        renderer = Mock(spec=MiniFreakRenderer)
        renderer.plugin_identity = "MiniFreak V test build"
        renderer.render_candidate.return_value = RenderedPhrase(
            np.full((2, RATE // 4), 0.1, dtype=np.float32),
            RATE,
            b"state",
            {"Vcf_Cutoff": 0.5},
            "test",
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "preset"
            source.write_bytes(b"source")
            cache = RenderCache(root / "cache", renderer, config, "midi 1")
            first = cache.render(source, {})
            self.assertFalse(first.cache_hit)

            reopened = RenderCache(root / "cache", renderer, config, "midi 1")
            saved = reopened.render(source, {})
            self.assertTrue(saved.cache_hit)
            self.assertEqual(saved.settings, {"Vcf_Cutoff": 0.5})
            self.assertEqual(renderer.render_candidate.call_count, 1)
            renderer.render.assert_not_called()

            first.wav.write_bytes(b"incomplete wav")
            replaced = reopened.render(source, {})
            self.assertEqual(replaced.key, first.key)
            self.assertFalse(replaced.cache_hit)
            self.assertEqual(renderer.render_candidate.call_count, 2)

            metadata = replaced.wav.with_name("entry.json")
            invalid_settings: tuple[object, ...] = (None, [], {"Vcf_Cutoff": float("nan")})
            for bad_settings in invalid_settings:
                record = json.loads(metadata.read_text())
                record["settings"] = bad_settings
                metadata.write_text(json.dumps(record))
                self.assertFalse(reopened.render(source, {}).cache_hit)
            self.assertEqual(reopened.hits, 1)
            self.assertEqual(renderer.render_candidate.call_count, 5)

            changed_midi = RenderCache(root / "cache", renderer, config, "midi 2")
            self.assertNotEqual(first.key, changed_midi.render(source, {}).key)
            self.assertEqual(renderer.render_candidate.call_count, 6)

    def test_invalid_archive_leaves_partial_shortlist_and_verified_ab(self) -> None:
        with (
            tempfile.TemporaryDirectory() as temp,
            patch("minifreak_lab.matcher.MiniFreakRenderer") as renderer_type,
        ):
            root = Path(temp)
            target, midi = root / "reference.wav", root / "phrase.mid"
            audio = np.full((2, RATE), 0.1, dtype=np.float32)
            write_raw_wav(target, audio, RATE)
            midi.write_bytes(b"performance")
            bad, good = root / "broken.mnfx", root / "valid.native"
            bad.write_bytes(b"bad zip")
            good.write_bytes(b"preset")
            renderer = renderer_type.return_value.__enter__.return_value
            renderer.plugin_identity = "test VST"
            renderer.plugin_version = "test"
            renderer.midi_info = MidiPhrase((), ((0.1, 0.5),), 0.5)
            patch_info = PatchInspection("Valid", {}, {}, (), ())
            renderer.inspect.side_effect = [BadZipFile("Archive damaged"), patch_info, patch_info]
            renderer.render.return_value = RenderedPhrase(
                audio, RATE, b"preset", {"Vcf_Cutoff": 0.5}, "test"
            )
            renderer.render_candidate.return_value = renderer.render.return_value
            out = root / "out"
            status = match(
                target,
                midi,
                out,
                root / "cache",
                presets=(str(bad), str(good)),
                tail_seconds=0.5,
                max_trials=0,
            )
            self.assertEqual(status, "partial_shortlist")
            report = json.loads((out / "manifest.json").read_text())
            self.assertEqual(report["factory_candidates"][0]["status"], "invalid_preset")
            self.assertEqual(
                report["shortlist_availability"], {"required": 3, "available": 1, "complete": False}
            )
            self.assertTrue(all(report[label]["reload_validation_passed"] for label in ("A", "B")))
            self.assertEqual(report["comparison"]["improvement_evidence"], "insufficient_evidence")

    def test_reload_checks_raw_gain_independently_of_normalized_features(self) -> None:
        phrase = MidiPhrase((), ((0.01, 0.06),), 0.08)
        timeline = np.arange(RATE // 8) / RATE
        signal = (0.2 * np.sin(2 * np.pi * 360 * timeline)).astype(np.float32)
        audio = np.stack((signal, signal))
        reference = measure(audio, RATE, phrase.note_spans)
        settings = {"Vcf_Cutoff": 0.5}
        for gains, expected in (((0.5, 0.5, 0.5), False), ((0.98, 1.01, 1.02), True)):
            with self.subTest(gains=gains), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                (root / "reloads").mkdir()
                source = root / "preset"
                source.write_bytes(b"preset")
                wav = root / "before.wav"
                write_raw_wav(wav, audio, RATE)
                artifacts = CachedRender("test", wav, source, settings, False, 0)
                candidate = Candidate(artifacts, reference, {"score": 0.0})
                renderer = Mock(spec=MiniFreakRenderer)
                renderer.midi_info = phrase
                renderer.render_candidate.return_value = RenderedPhrase(
                    audio, RATE, b"preset", settings, "test"
                )
                renderer.render.side_effect = [
                    RenderedPhrase(audio * gain, RATE, b"preset", settings, "test")
                    for gain in gains
                ]
                report = _verify(root, "B", candidate, renderer, reference, {}, source=source)
                self.assertEqual(report["reload_validation_passed"], expected)
                self.assertEqual(report["reload_rms_validation_passed"], expected)
                for take in report["fresh_reloads"]:
                    self.assertLess(take["pre_save_distance"]["score"], 1e-7)
                self.assertAlmostEqual(
                    report["fresh_reloads"][0]["pre_save_rms_difference_db"],
                    20 * np.log10(gains[0]),
                    places=5,
                )

    def test_search_ranks_the_serialized_candidate_audio(self) -> None:
        with (
            tempfile.TemporaryDirectory() as temp,
            patch("minifreak_lab.matcher.MiniFreakRenderer") as renderer_type,
        ):
            root = Path(temp).resolve()
            target, midi, source = (root / name for name in ("target.wav", "notes.mid", "A.native"))
            midi.write_bytes(b"midi")
            source.write_bytes(b"source")
            timeline = np.arange(RATE // 8) / RATE
            target_audio, baseline_audio = (
                np.stack([0.15 * np.sin(2 * np.pi * frequency * timeline)] * 2).astype(np.float32)
                for frequency in (360, 560)
            )
            write_raw_wav(target, target_audio, RATE)
            renderer = renderer_type.return_value.__enter__.return_value
            renderer.plugin_identity = "test VST"
            renderer.plugin_version = "test"
            renderer.midi_info = MidiPhrase((), ((0.01, 0.06),), 0.08)
            cutoff = RawParameter("Vcf_Cutoff", "Cutoff", 0.5)
            renderer.inspect.return_value = PatchInspection(
                "Test", {cutoff.name: cutoff.value}, {cutoff.name: cutoff}, (), ()
            )
            a = RenderedPhrase(baseline_audio, RATE, b"A", {cutoff.name: cutoff.value}, "test")
            b = RenderedPhrase(target_audio, RATE, b"B", {cutoff.name: 0.3625}, "test")
            renderer.render_candidate.side_effect = [a, b, a, a, b, b, a, a, b, b]
            renderer.render.side_effect = [a, a, a, b, b, b] * 2
            output = root / "out"
            cache = root / "cache"

            def run(destination: Path) -> None:
                status = match(
                    target,
                    midi,
                    destination,
                    cache,
                    presets=(str(source),),
                    tail_seconds=0.045,
                    max_trials=1,
                    search_mode="filter",
                )
                self.assertEqual(status, "partial_shortlist")

            run(output)
            report = json.loads((output / "manifest.json").read_text())
            self.assertEqual(report["format"], "minifreak-lab.match.v1")
            self.assertEqual(report["candidate_audio_source"], "fresh_reload_of_serialized_state")
            self.assertEqual(report["tuning"]["selected_edits"], {cutoff.name: 0.3625})
            self.assertEqual(report["tuning"]["selected_score"], 0.0)
            baseline_key = report["A"]["pre_save"]["cache_key"]
            baseline = cache / baseline_key[:2] / baseline_key / "rendered.vstpreset"
            factory_call = call(source, edits={})
            tuned_call = call(baseline, edits={cutoff.name: 0.3625})
            repeats = [factory_call] * 2 + [tuned_call] * 2
            self.assertEqual(
                renderer.render_candidate.call_args_list, [factory_call, tuned_call, *repeats]
            )
            self.assertEqual(
                renderer.render.call_args_list,
                [call(output / "A.vstpreset")] * 3 + [call(output / "B.vstpreset")] * 3,
            )

            def cache_files() -> dict[Path, tuple[int, bytes]]:
                return {
                    path: (path.stat().st_mtime_ns, path.read_bytes())
                    for path in cache.rglob("*")
                    if path.is_file()
                }

            original_cache = cache_files()
            self.assertEqual(len(list(cache.rglob("entry.json"))), 2)
            cached_output = root / "cached-out"
            run(cached_output)
            cached_report = json.loads((cached_output / "manifest.json").read_text())
            self.assertEqual(renderer.render_candidate.call_args_list[6:], repeats)
            self.assertEqual(cache_files(), original_cache)
            self.assertEqual(cached_report["timing"]["cached_renders"], 2)
            self.assertEqual(cached_report["timing"]["search_render_attempts"], 0)
            for manifest in (report, cached_report):
                verification_seconds = sum(
                    take["elapsed_seconds"]
                    for label in ("A", "B")
                    for group in ("pre_save_repeats", "fresh_reloads")
                    for take in manifest[label][group]
                )
                self.assertEqual(manifest["timing"]["verification_render_attempts"], 10)
                self.assertAlmostEqual(
                    manifest["timing"]["verification_render_seconds"], verification_seconds
                )
            self.assertEqual(
                (output / "reloads/A-before.wav").read_bytes(),
                baseline.with_name("raw.wav").read_bytes(),
            )
            self.assertEqual(len(list((output / "reloads").glob("*.wav"))), 6)

    def test_blind_wavs_preserve_source_and_match_rms(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sources = [root / name for name in ("reference.wav", "A.wav", "B.wav")]
            wave = np.sin(np.arange(2400) / 30).astype(np.float32)
            for source, amplitude in zip(sources, (0.4, 0.8, 0.1), strict=True):
                write_raw_wav(source, (amplitude * wave)[None, :], RATE)
            before = [source.read_bytes() for source in sources]
            key = blind_comparison(root, sources[0], sources[1], sources[2], seed=5)
            self.assertEqual(key["clips"]["01.wav"]["source"], "reference")
            gain = key["clips"]["01.wav"]["playback_gain"]
            self.assertGreater(gain, 0)
            reference, _ = read_wav(sources[0])
            first, rate = read_wav(root / "blind" / "01.wav")
            self.assertEqual(rate, RATE)
            np.testing.assert_allclose(
                first, np.repeat(reference, 2, axis=0) * gain, rtol=0, atol=2e-5
            )
            self.assertEqual(
                {row["source"] for row in key["clips"].values()}, {"reference", "A", "B"}
            )
            rms = []
            for path in sorted((root / "blind").glob("*.wav")):
                audio, _ = read_wav(path)
                self.assertEqual(audio.shape[0], 2)
                rms.append(float(np.sqrt(np.mean(audio**2))))
            self.assertLess(max(rms) - min(rms), 1e-7)
            self.assertEqual([source.read_bytes() for source in sources], before)
