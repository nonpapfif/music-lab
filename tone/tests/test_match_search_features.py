import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from minifreak_lab.match_features import measure
from minifreak_lab.match_midi import MidiPhrase
from minifreak_lab.match_render import PatchInspection, RenderedPhrase, write_raw_wav
from minifreak_lab.match_search_features import (
    classify_sound,
    factory_ranking_score,
    measure_search,
    search_components,
)
from minifreak_lab.matcher import match


class MatchSearchFeatureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rate = 48000
        self.timeline = np.arange(self.rate) / self.rate
        self.spans = ((0.05, 0.35), (0.45, 0.75))
        gate = ((self.timeline >= 0.05) & (self.timeline < 0.35)) | (
            (self.timeline >= 0.45) & (self.timeline < 0.75)
        )
        self.signal = 0.2 * gate * np.sin(2 * np.pi * 440 * self.timeline)

    def test_identical_and_gain_scaled_profiles(self) -> None:
        reference = measure(self.signal, self.rate, self.spans)
        scaled = measure(0.25 * self.signal, self.rate, self.spans)
        components = search_components(
            reference, scaled, measure_search(reference), measure_search(scaled)
        )
        for key, value in components.items():
            self.assertLess(value, 1e-7, key)
        self.assertNotIn("width", components)

    def test_shared_activity_ignores_noise_during_gap_but_not_wrong_pitch(self) -> None:
        # Same note timbre, untranslated accompaniment in the silent region.
        gap = (self.timeline > 0.8) & (self.timeline < 0.99)
        contaminated = self.signal + 0.25 * gap * np.sin(2 * np.pi * 1500 * self.timeline)
        target = measure(contaminated, self.rate, self.spans)
        right = measure(self.signal, self.rate, self.spans)
        wrong = measure(
            self.signal * np.cos(2 * np.pi * 260 * self.timeline), self.rate, self.spans
        )
        target_profile = measure_search(target)
        correct = search_components(target, right, target_profile, measure_search(right))
        incorrect = search_components(target, wrong, target_profile, measure_search(wrong))
        self.assertLess(correct["shared"], correct["baseline"])
        self.assertLess(correct["shared"], incorrect["shared"])
        self.assertLess(correct["coverage"], incorrect["coverage"])

    def test_motion_and_width_change(self) -> None:
        target = measure(np.stack((self.signal, self.signal)), self.rate, self.spans)
        modulated = self.signal * (0.6 + 0.4 * np.sin(2 * np.pi * 6 * self.timeline))
        altered = measure(np.stack((modulated, -modulated)), self.rate, self.spans)
        components = search_components(
            target, altered, measure_search(target), measure_search(altered)
        )
        self.assertGreater(components["motion"], 0)
        self.assertGreater(components["width"], 0.1)

    def test_short_phrase_is_finite(self) -> None:
        features = measure(np.full(512, 0.1), 48000, ((0.001, 0.008),))
        profile = measure_search(features)
        values = search_components(features, features, profile, profile)
        self.assertTrue(all(np.isfinite(value) for value in values.values()))
        self.assertTrue(all(abs(value) < 1e-7 for value in values.values()))

    def test_class_distances_use_acoustic_neighbors(self) -> None:
        def values(distance: float) -> dict[str, float]:
            return dict.fromkeys(("broad", "cepstral", "envelope", "motion"), distance)

        components = {
            "a": values(0.2),
            "b": values(0.25),
            "c": values(0.8),
            "d": values(0.9),
            "e": values(0.45),
            "f": values(0.5),
        }
        labels = {"a": "pad", "b": "pad", "c": "pad", "d": "pad", "e": "lead", "f": "lead"}
        classification = classify_sound(components, labels)
        self.assertLess(classification["pad"], classification["lead"])

    def test_ranking_score_uses_the_frozen_tuning_weights(self) -> None:
        a = measure(self.signal, self.rate, self.spans)
        b = measure(self.signal * np.cos(2 * np.pi * 260 * self.timeline), self.rate, self.spans)
        components = search_components(a, b, measure_search(a), measure_search(b))
        self.assertAlmostEqual(
            factory_ranking_score(a, b, components["baseline"]),
            0.5 * (components["baseline"] + components["shared"]),
        )

    def test_match_preserves_baseline_and_accepts_opt_in_ranking(self) -> None:
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                with (
                    tempfile.TemporaryDirectory() as temporary,
                    patch("minifreak_lab.matcher.MiniFreakRenderer") as renderer_type,
                    patch(
                        "minifreak_lab.matcher.factory_ranking_score", side_effect=(0.9, 0.1)
                    ) as ranking,
                ):
                    root = Path(temporary)
                    inputs = root / "inputs"
                    inputs.mkdir()
                    alias = root / "input-link"
                    alias.symlink_to(inputs, target_is_directory=True)
                    source_a, source_b = alias / "a.native", alias / "b.native"
                    source_a.write_bytes(b"a")
                    source_b.write_bytes(b"b")
                    midi, target = alias / "phrase.mid", alias / "reference.wav"
                    midi.write_bytes(b"midi")
                    audio = np.stack((self.signal, self.signal)).astype(np.float32)
                    write_raw_wav(target, audio, self.rate)
                    other = np.stack([0.15 * np.sin(2 * np.pi * 560 * self.timeline)] * 2).astype(
                        np.float32
                    )
                    original = RenderedPhrase(audio, self.rate, b"a", {"Vcf_Cutoff": 0.4}, "test")
                    selected = RenderedPhrase(other, self.rate, b"b", {"Vcf_Cutoff": 0.5}, "test")
                    renderer = renderer_type.return_value.__enter__.return_value
                    renderer.plugin_identity = "test"
                    renderer.plugin_version = "test"
                    renderer.midi_info = MidiPhrase((), self.spans, 0.8)
                    renderer.inspect.return_value = PatchInspection("Test", {}, {}, (), ())
                    expected = selected if enabled else original
                    renderer.render_candidate.side_effect = [original, selected] + [expected] * 8
                    renderer.render.return_value = expected
                    out = root / "match"
                    if enabled:
                        status = match(
                            target,
                            midi,
                            out,
                            root / "cache",
                            presets=(str(source_a), str(source_b)),
                            tail_seconds=0.2,
                            max_trials=0,
                            factory_ranking="shared",
                        )
                    else:
                        status = match(
                            target,
                            midi,
                            out,
                            root / "cache",
                            presets=(str(source_a), str(source_b)),
                            tail_seconds=0.2,
                            max_trials=0,
                        )
                    self.assertEqual(status, "partial_shortlist")
                    self.assertEqual(ranking.call_count, 2 if enabled else 0)
                    manifest = json.loads((out / "manifest.json").read_text())
                    self.assertEqual(
                        manifest["selected_source"]["source"],
                        str((source_b if enabled else source_a).resolve()),
                    )
                    self.assertEqual(manifest["reference"]["source"], str(target.resolve()))
                    self.assertEqual(manifest["midi"]["source"], str(midi.resolve()))
                    self.assertEqual(
                        manifest["shortlist"][0]["ranking_score"], 0.1 if enabled else 0.0
                    )
                    self.assertEqual(manifest["factory_candidates"][0]["score"], 0.0)
                    if enabled:
                        self.assertGreater(manifest["tuning"]["baseline_score"], 0.0)
                    else:
                        self.assertEqual(manifest["tuning"]["baseline_score"], 0.0)
                    self.assertEqual(
                        manifest["factory_ranking"]["weights"],
                        {"baseline": 0.5, "shared": 0.5} if enabled else {"baseline": 1.0},
                    )


if __name__ == "__main__":
    unittest.main()
