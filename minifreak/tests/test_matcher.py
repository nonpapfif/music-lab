import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from zipfile import BadZipFile

import numpy as np

from minifreak_lab.match_features import distance, measure, read_wav
from minifreak_lab.match_midi import MidiPhrase
from minifreak_lab.match_render import (
    MiniFreakRenderer,
    PatchInspection,
    RenderConfig,
    RenderedPhrase,
    write_raw_wav,
)
from minifreak_lab.matcher import RenderCache, blind_comparison, match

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


class MatchArtifactsTest(unittest.TestCase):
    def test_cache_reopens_and_recovers_a_partial_entry(self) -> None:
        config = RenderConfig()
        renderer = Mock(spec=MiniFreakRenderer)
        renderer.plugin_identity = "MiniFreak V test build"
        renderer.render.return_value = RenderedPhrase(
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
            self.assertEqual(renderer.render.call_count, 1)

            first.wav.write_bytes(b"incomplete wav")
            replaced = reopened.render(source, {})
            self.assertEqual(replaced.key, first.key)
            self.assertFalse(replaced.cache_hit)
            self.assertEqual(renderer.render.call_count, 2)

            metadata = replaced.wav.with_name("entry.json")
            invalid_settings: tuple[object, ...] = (None, [], {"Vcf_Cutoff": float("nan")})
            for bad_settings in invalid_settings:
                record = json.loads(metadata.read_text())
                record["settings"] = bad_settings
                metadata.write_text(json.dumps(record))
                self.assertFalse(reopened.render(source, {}).cache_hit)
            self.assertEqual(reopened.hits, 1)
            self.assertEqual(renderer.render.call_count, 5)

            changed_midi = RenderCache(root / "cache", renderer, config, "midi 2")
            self.assertNotEqual(first.key, changed_midi.render(source, {}).key)
            self.assertEqual(renderer.render.call_count, 6)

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
