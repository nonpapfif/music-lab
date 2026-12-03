import tempfile
import unittest
from pathlib import Path

import numpy as np

from minifreak_lab.match_midi import read_midi
from research.synth_rank_eval import mfcc, score
from research.synth_tone_eval import labeled_category, performance


class SynthToneEvaluationTest(unittest.TestCase):
    def test_performance_contains_short_long_and_polyphonic_notes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            midi = Path(temporary) / "phrase.mid"
            performance(midi)
            phrase = read_midi(midi)
        self.assertEqual(len(phrase.note_spans), 5)
        self.assertEqual(len(set(phrase.note_spans)), 3)
        self.assertAlmostEqual(phrase.duration_seconds, 2.2)
        self.assertTrue(all(stop <= phrase.duration_seconds for _, stop in phrase.note_spans))

    def test_factory_taxonomy_is_not_inferred_from_name(self) -> None:
        self.assertEqual(labeled_category({"category": "Pad", "subtype": "Evolving Pad"}), "pad")
        self.assertEqual(labeled_category({"category": "Keys", "subtype": "Plucked Keys"}), "pluck")
        self.assertEqual(labeled_category({"category": "Electric Piano", "subtype": None}), "ep")

    def test_mfcc_ignores_overall_gain_and_responds_to_timbre(self) -> None:
        seconds = np.arange(4800) / 48000
        target = np.sin(2 * np.pi * 440 * seconds)[None, :]
        candidate = target + 0.4 * np.sin(2 * np.pi * 1320 * seconds)
        feature = mfcc(target, 48000)
        self.assertTrue(np.allclose(feature, mfcc(target * 0.1, 48000), atol=1e-7))
        self.assertGreater(float(np.mean(np.abs(feature - mfcc(candidate, 48000)))), 0.1)

    def test_optional_distance_components_are_renormalized(self) -> None:
        value = score(
            {"baseline": 0.4, "shared": 0.2}, {"baseline": 0.5, "shared": 0.5, "width": 0.1}
        )
        self.assertAlmostEqual(value, 0.3)


if __name__ == "__main__":
    unittest.main()
