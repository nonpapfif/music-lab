import json
import tempfile
import unittest
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from itertools import count
from pathlib import Path
from shutil import copyfile
from typing import Any
from unittest.mock import Mock, call, patch
from zipfile import BadZipFile

import numpy as np
from numpy.typing import NDArray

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

    def run_match(
        self,
        before: Sequence[RenderedPhrase | Exception],
        after: Sequence[RenderedPhrase | Exception],
        *,
        tuned: bool = False,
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
            write_raw_wav(target, self.take(offset=-0.01).audio, RATE)
            renderer.render_candidate.side_effect = list(before[:1]) + list(before[1:]) * 2
            renderer.render.side_effect = list(after) * 2
            if tuned:
                baseline = self.take(frequency=560)
                cutoff = RawParameter("Vcf_Cutoff", "Cutoff", 0.5)
                renderer.inspect.return_value = PatchInspection(
                    "Test", baseline.raw_readback, {cutoff.name: cutoff}, (), ()
                )
                renderer.render_candidate.side_effect = (
                    [baseline, before[0]] + [baseline] * 4 + list(before[1:])
                )
                renderer.render.side_effect = [baseline] * 5 + list(after)
            output = root / "out"
            match(
                target,
                midi,
                output,
                root / "cache",
                presets=(str(source),),
                tail_seconds=0.045,
                max_trials=int(tuned),
                search_mode="filter",
            )
            report: dict[str, Any] = json.loads((output / "manifest.json").read_text())
            return report

    def verify(
        self,
        before: Sequence[RenderedPhrase | Exception],
        after: Sequence[RenderedPhrase | Exception],
        *,
        tuned: bool = False,
    ) -> dict[str, Any]:
        report = self.run_match(before, after, tuned=tuned)
        self.assertIn(report["status"], ("partial_shortlist", "reload_validation_failed"))
        if tuned:
            self.assertEqual(report["tuning"]["selected_edits"], {"Vcf_Cutoff": 0.3625})
        verification: dict[str, Any] = report["B" if tuned else "A"]
        return verification

    def verify_distances(
        self,
        score: Callable[[int, int], float],
        *,
        pairs: list[tuple[int, int]] | None = None,
    ) -> dict[str, Any]:
        def fake_distance(a: PhraseFeatures, b: PhraseFeatures) -> dict[str, float]:
            left, right = (round((take.peak - 0.3) * 1000) for take in (a, b))
            if left == -10:
                return {"score": 0.0}
            if pairs is not None:
                pairs.append((left, right))
            return {"score": score(left, right)}

        with patch("minifreak_lab.matcher.distance", side_effect=fake_distance):
            takes = [self.take(offset=i / 1000) for i in range(10)]
            return self.verify(list(takes[:5]), list(takes[5:]))

    def test_noisy_unchanged_preset_passes(self) -> None:
        offsets = (0.007, 0.001, 0.002, 0.002, 0.003, 0.0015, 0.002, 0.0025, 0.006, 0.004)
        report = self.verify_distances(lambda left, right: abs(offsets[left] - offsets[right]))
        self.assertTrue(report["reload_validation_passed"])
        self.assertAlmostEqual(report["fresh_reloads"][0]["pre_save_distance"]["score"], 0.0055)

    def test_noisy_pre_save_group_does_not_hide_a_real_change(self) -> None:
        def score(left: int, right: int) -> float:
            if right < 5:
                return 0.106
            if left >= 5:
                return 0.020
            return (0.129, 0.130, 0.131, 0.213, 0.217)[left]

        report = self.verify_distances(score)
        self.assertTrue(report["reload_rms_validation_passed"])
        self.assertFalse(report["reload_validation_passed"])
        self.assertAlmostEqual(report["reload_distance_gap"], 0.101)
        self.assertAlmostEqual(report["reload_distance_gap_limit"], 0.0315)

    def test_real_timbre_change_exceeds_stable_and_noisy_variation(self) -> None:
        for before, after in (
            ((360,) * 5, (560,) * 5),
            ((358, 360, 362, 359, 361), (558, 560, 562, 559, 561)),
        ):
            with self.subTest(before=before, after=after):
                report = self.verify(
                    [self.take(frequency=frequency) for frequency in before],
                    [self.take(frequency=frequency) for frequency in after],
                )
                self.assertTrue(report["reload_rms_validation_passed"])
                self.assertFalse(report["reload_validation_passed"])
                self.assertGreater(
                    report["reload_distance_gap"], report["reload_distance_gap_limit"]
                )

    def test_isolated_outlier_cancels_in_either_group(self) -> None:
        for outlier in (0, 5):
            with self.subTest(outlier=outlier):
                def score(left: int, right: int, outlier: int = outlier) -> float:
                    return 0.06 if outlier in (left, right) else 0.0

                report = self.verify_distances(score)
                self.assertTrue(report["reload_validation_passed"])
                self.assertAlmostEqual(report["reload_distance_gap"], 0.0)
                self.assertAlmostEqual(report["reload_distance_gap_limit"], 0.006)

    def test_distances_cover_each_pair_once_in_group_order(self) -> None:
        pairs: list[tuple[int, int]] = []

        def score(left: int, right: int) -> float:
            return (left * 10 + right) / 1000

        report = self.verify_distances(score, pairs=pairs)
        before = [(i, j) for i in range(5) for j in range(i + 1, 5)]
        after = [(i, j) for i in range(5, 10) for j in range(i + 1, 10)]
        cross = [(i, j) for i in range(5) for j in range(5, 10)]
        self.assertEqual(pairs, (cross[:5] + after + before + cross[5:]) * 2)
        self.assertEqual(report["pre_save_repeat_pairwise_distances"], [score(*p) for p in before])
        self.assertEqual(report["repeat_pairwise_distances"], [score(*p) for p in after])
        self.assertEqual(
            [row["pre_save_distance"]["score"] for row in report["fresh_reloads"]],
            [score(*p) for p in cross[:5]],
        )
        self.assertAlmostEqual(report["reload_distance_gap"], -0.0135)

    def test_gap_floor_factor_boundary_and_sign(self) -> None:
        for within, cross, limit, passed in (
            (0.0, 0.005, 0.005, True),
            (0.0, 0.00501, 0.005, False),
            (0.125, 0.1875, 0.0625, True),
            (0.125, 0.1876, 0.0625, False),
            (0.125, 0.03125, 0.0625, True),
        ):
            with self.subTest(within=within, cross=cross):
                def score(
                    left: int, right: int, cross: float = cross, within: float = within
                ) -> float:
                    return cross if left < 5 <= right else within

                report = self.verify_distances(score)
                self.assertEqual(report["reload_validation_passed"], passed)
                self.assertAlmostEqual(report["reload_distance_gap"], cross - within)
                self.assertAlmostEqual(report["reload_distance_gap_limit"], limit)

    def test_last_missing_render_in_either_group_fails(self) -> None:
        take = self.take()
        for missing_before_save in (True, False):
            with self.subTest(missing_before_save=missing_before_save):
                missing: list[RenderedPhrase | Exception] = [take] * 4
                missing.append(RuntimeError("no rendered audio"))
                complete: list[RenderedPhrase | Exception] = [take] * 5
                before, after = (missing, complete) if missing_before_save else (complete, missing)
                report = self.verify(before, after)
                self.assertFalse(report["reload_validation_passed"])
                self.assertIsNone(report["reload_distance_gap"])
                self.assertIsNone(report["reload_distance_gap_limit"])

    def test_verification_totals_survive_file_errors(self) -> None:
        take = self.take()
        for fail_name, attempts in (
            ("source.native", 0), ("A.vstpreset", 4), ("A-5.wav", 9), ("B.vstpreset", 13),
        ):
            with self.subTest(failure=fail_name):
                def copy(source: Path, target: Path, name: str = fail_name) -> None:
                    if target.name == name:
                        raise OSError(f"cannot copy {name}")
                    copyfile(source, target)

                def write(
                    target: Path, audio: NDArray[np.float32], rate: int, name: str = fail_name
                ) -> None:
                    if target.name == name:
                        raise OSError(f"cannot write {name}")
                    write_raw_wav(target, audio, rate)

                with (
                    patch("minifreak_lab.matcher.shutil.copyfile", side_effect=copy),
                    patch("minifreak_lab.matcher.write_raw_wav", side_effect=write),
                    patch("minifreak_lab.matcher.time.monotonic", side_effect=count()),
                ):
                    report = self.run_match([take] * 5, [take] * 5)
                self.assertEqual(report["status"], "failed")
                self.assertIn(fail_name, report["error"])
                self.assertEqual(report["timing"]["verification_render_attempts"], attempts)
                self.assertEqual(report["timing"]["verification_render_seconds"], float(attempts))

    def test_verification_totals_include_handled_render_errors(self) -> None:
        take = self.take()
        with patch("minifreak_lab.matcher.time.monotonic", side_effect=count()):
            report = self.run_match([take] * 5, [take] * 4 + [RuntimeError("no render")])
        self.assertEqual(report["status"], "reload_validation_failed")
        self.assertEqual(report["timing"]["verification_render_attempts"], 18)
        self.assertEqual(report["timing"]["verification_render_seconds"], 18.0)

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
                    before: list[RenderedPhrase | Exception] = [take] * 5
                    after: list[RenderedPhrase | Exception] = [take] * 5
                    if group == "pre_save_repeats":
                        before[1] = failed
                    else:
                        after[0] = failed
                    report = self.verify(before, after)
                    self.assertFalse(report["reload_validation_passed"])
                    self.assertEqual(len(report["pre_save_repeats"]), 4)
                    self.assertEqual(len(report["fresh_reloads"]), 5)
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
        report = self.verify([take, shorter, close, take, take], [longer, take, close, take, take])
        self.assertTrue(report["reload_validation_passed"])

    def test_clipping_in_trimmed_frame_fails_before_save_and_on_reload(self) -> None:
        take = self.take()
        audio = np.pad(take.audio, ((0, 0), (0, 1)))
        audio[1, -1] = -1.25
        clipped = replace(take, audio=audio)
        for before, after, field in (
            ([take] * 4 + [clipped], [take] * 5, "pre_save_repeats"),
            ([take] * 5, [take] * 4 + [clipped], "fresh_reloads"),
        ):
            with self.subTest(field=field):
                report = self.verify(before, after)
                self.assertFalse(report["reload_validation_passed"])
                self.assertIsNone(report["reload_distance_gap"])
                analysis = report[field][-1]["audio"]
                self.assertEqual(analysis["raw_peak"], 1.25)
                self.assertTrue(analysis["clipping_or_full_scale"])
                self.assertEqual(analysis["raw_rms"], report[field][0]["audio"]["raw_rms"])

        search = self.verify([clipped] + [take] * 4, [take] * 5)
        self.assertTrue(search["reload_validation_passed"])
        self.assertEqual(search["pre_save"]["audio"]["raw_peak"], float(take.audio[0, 0]))

    def test_last_reload_must_match_requested_edit_as_well_as_saved_candidate(self) -> None:
        take = self.take()
        candidate = replace(take, raw_readback={**take.raw_readback, "Vcf_Cutoff": 0.3626})
        last = replace(take, raw_readback={**take.raw_readback, "Vcf_Cutoff": 0.36271})
        report = self.verify([candidate] * 5, [candidate] * 4 + [last], tuned=True)
        self.assertEqual(report["fresh_reloads"][-1]["state_mismatches"], ["Vcf_Cutoff"])
        self.assertFalse(report["reload_validation_passed"])

    def test_reload_rejects_a_changed_derived_value_in_newly_saved_preset(self) -> None:
        take = self.take()
        saved = replace(take, raw_readback={**take.raw_readback, "__Macro3": 0.25})
        restored = replace(saved, raw_readback={**saved.raw_readback, "__Macro3": 0.75})
        report = self.verify([saved] * 5, [saved] * 4 + [restored])
        self.assertEqual(report["fresh_reloads"][-1]["state_mismatches"], ["__Macro3"])
        self.assertFalse(report["reload_validation_passed"])

    def test_rms_shift_rejects_level_drop_despite_outlier_in_either_group(self) -> None:
        for before, after in (
            ((1, 1, 1, 1, 2), (0.5,) * 5),
            ((1,) * 5, (0.5, 0.5, 0.5, 0.5, 0.9)),
        ):
            with self.subTest(before=before, after=after):
                report = self.verify(
                    [self.take(gain=gain) for gain in before],
                    [self.take(gain=gain) for gain in after],
                )
                self.assertFalse(report["reload_rms_validation_passed"])
                self.assertFalse(report["reload_validation_passed"])
                self.assertAlmostEqual(report["reload_rms_db_shift"], 20 * np.log10(2))
                self.assertEqual(report["reload_rms_db_shift_limit"], 0.1)

    def test_rms_accepts_unchanged_medians_with_one_outlier_in_either_group(self) -> None:
        take, outlier = self.take(), self.take(gain=2.0)
        for before, after in (
            ([outlier] + [take] * 4, [take] * 5), ([take] * 5, [take] * 4 + [outlier])
        ):
            with self.subTest(outlier_before_save=before[0] is outlier):
                report = self.verify(before, after)
                self.assertTrue(report["reload_rms_validation_passed"])
                self.assertEqual(report["reload_rms_db_shift"], 0.0)
                self.assertEqual(report["reload_rms_db_shift_limit"], 0.1)

    def test_rms_gap_accepts_natural_celestial_variation_and_rejects_real_drop(self) -> None:
        # A partition of the historical unchanged Celestial pool. The two medians
        # are unusually far apart, although the pairwise gap is within variation.
        before = (-31.201, -31.477, -30.525, -31.343, -30.964)
        after = (-31.411, -32.736, -32.309, -33.236, -32.756)
        for offset, expected in ((0.0, True), (-3.0, False)):
            with self.subTest(offset=offset):
                report = self.verify(
                    [self.take(gain=10 ** (db / 20)) for db in before],
                    [self.take(gain=10 ** ((db + offset) / 20)) for db in after],
                )
                self.assertEqual(report["reload_rms_validation_passed"], expected)
                self.assertEqual(report["reload_validation_passed"], expected)
                self.assertGreater(
                    report["reload_rms_db_shift"], report["reload_rms_db_shift_limit"]
                )
                self.assertEqual(
                    report["reload_rms_db_gap"] <= report["reload_rms_db_gap_limit"],
                    expected,
                )

    def test_rms_gap_limit_retains_robust_median_cap(self) -> None:
        # Only one pre-save render is abnormally loud. Its effect on the mean
        # within-group spread must not mask a consistent gain change.
        report = self.verify(
            [self.take(gain=0.01)] * 4 + [self.take(gain=1.0)],
            [self.take(gain=0.005)] * 5,
        )
        self.assertAlmostEqual(report["reload_rms_db_gap_limit"], 0.1)
        self.assertFalse(report["reload_rms_validation_passed"])

    def test_rms_compares_to_the_pre_save_median_even_if_the_candidate_is_an_outlier(self) -> None:
        take, candidate = self.take(), self.take(gain=10 ** (0.2 / 20))
        reload = self.take(gain=10 ** (-0.075 / 20))
        report = self.verify([candidate] + [take] * 4, [reload] * 5)
        self.assertTrue(report["reload_rms_validation_passed"])

    def test_rms_checks_last_reload_even_if_the_group_shift_passes(self) -> None:
        usual = self.take(gain=10 ** (-0.075 / 20))
        last = self.take(gain=10 ** (-0.275 / 20))
        report = self.verify([self.take()] * 5, [usual] * 4 + [last])
        self.assertLess(report["reload_rms_db_shift"], report["reload_rms_db_shift_limit"])
        self.assertFalse(report["reload_rms_validation_passed"])

    def test_rms_shift_limit_uses_all_twenty_within_group_pairs(self) -> None:
        before, after = (0, 0, 0, 0.3, 0.6), (0, 0, 0, 0, 0.2)
        report = self.verify(
            [self.take(gain=10 ** (db / 20)) for db in before],
            [self.take(gain=10 ** (db / 20)) for db in after],
        )
        for values, field in (
            (before, "pre_save_repeat_pairwise_rms_db"), (after, "repeat_pairwise_rms_db")
        ):
            pairs = [abs(left - right) for i, left in enumerate(values) for right in values[i + 1:]]
            self.assertEqual(len(report[field]), 10)
            np.testing.assert_allclose(report[field], pairs, atol=1e-6)
        self.assertAlmostEqual(report["reload_rms_db_shift_limit"], 0.6, places=5)

    def test_rms_shift_equal_to_floor_passes(self) -> None:
        take = self.take()
        with patch("minifreak_lab.matcher.math.log10", side_effect=([-0.005] * 5 + [0.0] * 5) * 2):
            report = self.verify([take] * 5, [take] * 5)
        self.assertEqual(report["reload_rms_db_shift"], report["reload_rms_db_shift_limit"])
        self.assertEqual(report["reload_rms_db_shift"], 0.1)
        self.assertTrue(report["reload_rms_validation_passed"])

    def test_rms_uses_pre_save_center_and_detects_diff_in_noisy_preset(self) -> None:
        for before, after, passed in (
            ((1.0, 1.05, 1.05, 1.05, 1.06), (1.07,) * 5, False),
            ((1.0,) * 5, (0.5,) * 5, False),
            ((0.98, 1.01, 1.02, 1.035, 0.97), (0.75, 0.78, 0.79, 0.80, 0.76), False),
        ):
            with self.subTest(before=before, after=after):
                report = self.verify(
                    [self.take(gain=gain) for gain in before],
                    [self.take(gain=gain) for gain in after],
                )
                self.assertEqual(report["reload_rms_validation_passed"], passed)
                self.assertEqual(report["reload_validation_passed"], passed)
                spread = max(max(before) / min(before), max(after) / min(after))
                self.assertAlmostEqual(
                    report["reload_rms_db_limit"], max(0.1, 1.25 * 20 * np.log10(spread)), places=5
                )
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
        for gains, expected in (((0.5,) * 5, False), ((0.98, 1.01, 1.02, 0.99, 1.0), True)):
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
                report = _verify(
                    root, "B", candidate, renderer, reference, {},
                    source=source, record_render=Mock(),
                )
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
            renderer.render_candidate.side_effect = [a, b] + ([a] * 4 + [b] * 4) * 2
            renderer.render.side_effect = ([a] * 5 + [b] * 5) * 2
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
            self.assertEqual(report["candidate_audio_source"], "fresh_reload_of_serialized_state")
            self.assertEqual(report["tuning"]["selected_edits"], {cutoff.name: 0.3625})
            self.assertEqual(report["tuning"]["selected_score"], 0.0)
            baseline_key = report["A"]["pre_save"]["cache_key"]
            baseline = cache / baseline_key[:2] / baseline_key / "rendered.vstpreset"
            factory_call = call(source, edits={})
            tuned_call = call(baseline, edits={cutoff.name: 0.3625})
            repeats = [factory_call] * 4 + [tuned_call] * 4
            self.assertEqual(
                renderer.render_candidate.call_args_list, [factory_call, tuned_call, *repeats]
            )
            self.assertEqual(
                renderer.render.call_args_list,
                [call(output / "A.vstpreset")] * 5 + [call(output / "B.vstpreset")] * 5,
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
            self.assertEqual(renderer.render_candidate.call_args_list[10:], repeats)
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
                self.assertEqual(manifest["timing"]["verification_render_attempts"], 18)
                self.assertAlmostEqual(
                    manifest["timing"]["verification_render_seconds"], verification_seconds
                )
            self.assertEqual(
                (output / "reloads/A-before.wav").read_bytes(),
                baseline.with_name("raw.wav").read_bytes(),
            )
            for label in ("A", "B"):
                paths = [f"{label}.wav"] + [f"reloads/{label}-{i}.wav" for i in range(2, 6)]
                self.assertEqual([row["file"] for row in report[label]["fresh_reloads"]], paths)
                self.assertTrue(all((output / path).is_file() for path in paths))
                self.assertNotIn("reload_distance_limit", report[label])
                self.assertNotIn("pre_save_reload_distance_median", report[label])
            self.assertEqual(report["format"], "minifreak-lab.match.v2")
            self.assertEqual(len(list((output / "reloads").glob("*.wav"))), 10)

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
