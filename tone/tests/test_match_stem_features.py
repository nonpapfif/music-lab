import unittest

import numpy as np

from minifreak_lab.match_features import measure
from minifreak_lab.match_stem_features import masked_distance, measure_stem, route_audio
from research.synth_stem_rank import _fit_ranker, _normalize, summarize


class StemFeaturesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rate = 48000
        self.t = np.arange(self.rate) / self.rate
        self.spans = ((0.1, 0.5), (0.6, 0.85))
        self.gate = ((self.t >= 0.1) & (self.t < 0.5)) | ((self.t >= 0.6) & (self.t < 0.85))
        self.audio = 0.15 * self.gate * np.sin(2 * np.pi * 440 * self.t)

    def test_route_only_sums_compatible_outputs(self) -> None:
        stems = {
            "synth": np.ones((2, 20)),
            "keys": np.ones((2, 20)) * 2,
            "organ": np.ones((2, 20)) * 3,
            "bass": np.ones((2, 20)) * 4,
        }
        self.assertTrue(np.all(route_audio(stems, "organ") == 6))
        self.assertTrue(np.all(route_audio(stems, "bass") == 7))
        self.assertTrue(np.all(route_audio(stems, "lead") == 3))
        self.assertTrue(np.all(route_audio(stems, "unknown") == 1))

    def test_masked_score_prefers_correct_pitch_and_envelope_with_bleed(self) -> None:
        target = self.audio + 0.06 * np.sin(2 * np.pi * 1900 * self.t)
        correct = measure_stem(
            measure(self.audio, self.rate, self.spans), self.rate, self.spans, noisy=False
        )
        wrong = measure_stem(
            measure(0.15 * self.gate * np.sin(2 * np.pi * 550 * self.t), self.rate, self.spans),
            self.rate,
            self.spans,
            noisy=False,
        )
        ref = measure_stem(
            measure(target, self.rate, self.spans), self.rate, self.spans, noisy=True
        )
        a, b = masked_distance(ref, correct), masked_distance(ref, wrong)
        self.assertLess(a["masked_spectral"], b["masked_spectral"])
        self.assertLess(a["missing_support"], b["missing_support"])
        self.assertLess(a["embedding"], b["embedding"])

    def test_noisy_profiles_finite_for_silent_and_short_regions(self) -> None:
        features = measure(np.zeros(512), 48000, ((0.002, 0.008),))
        profile = measure_stem(features, 48000, ((0.002, 0.008),), noisy=True)
        values = masked_distance(profile, profile)
        self.assertTrue(all(np.isfinite(x) for x in values.values()))

    def test_ranking_calibration_uses_only_provided_examples(self) -> None:
        # Column 0 ranks the supplied training truth correctly, column 1 does not.
        pair = np.array(
            [[[0.1, 0.8], [0.8, 0.1]], [[0.8, 0.1], [0.1, 0.8]], [[0.8, 0.1], [0.1, 0.8]]]
        )
        truth = np.array([0, 1, 0])
        weights = _fit_ranker(pair, truth, np.array([0, 1]))
        self.assertGreater(weights[0], weights[1])
        ranks = _normalize(pair) @ weights
        self.assertEqual(np.argmin(ranks[:2], axis=1).tolist(), [0, 1])

    def test_summary_preserves_paired_order_and_valid_parameter_count(self) -> None:
        scores = np.array([[0.1, 0.2], [0.5, 0.1]])
        matrix = {
            "truth": np.array([0, 0]),
            "mae": np.array([[np.nan, np.nan], [0.1, 0.4]]),
            "spectral": np.ones((2, 2)),
            "mfcc": np.zeros((2, 2)),
        }
        result = summarize(scores, matrix)
        self.assertEqual(result["ranks"], [1, 2])
        self.assertEqual(result["top1"], 0.5)
        self.assertEqual(result["mae_per_query"], [None, 0.4])


if __name__ == "__main__":
    unittest.main()
