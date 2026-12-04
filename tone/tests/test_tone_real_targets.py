"""Tests for the held-out scoring contract, without a plugin or hardware."""

import unittest

import numpy as np

from guitar_tone_features import RATE
from research.tone_real_targets import score
from research.tone_real_targets_compare import level_match
from research.tone_real_targets_summary import aggregate


class ToneRealTargetTests(unittest.TestCase):
    def setUp(self) -> None:
        t = np.arange(RATE * 2) / RATE
        self.low = np.sin(2 * np.pi * 440 * t)[None, :]
        self.high = np.sin(2 * np.pi * 880 * t)[None, :]

    def test_transport_is_gain_invariant_and_measured_in_octaves(self) -> None:
        same = score(self.low, self.low * .2, aligned=False)
        octave = score(self.low, self.high, aligned=False)
        self.assertLess(same["transport_octaves"], 1e-9)
        self.assertAlmostEqual(octave["transport_octaves"], 1, delta=.03)
        self.assertEqual(set(same), {"transport_octaves"})

    def test_clocked_metrics_distinguish_transposed_or_displaced_notes(self) -> None:
        reference = self.low.copy()
        reference[:, :RATE // 2] = 0
        same = score(reference, reference * .31, aligned=True)
        displaced = score(reference, np.roll(reference, RATE // 2, axis=1), aligned=True)
        octave = score(reference, self.high, aligned=True)
        self.assertLess(same["trajectory_mae_db"], 1e-9)
        self.assertGreater(displaced["trajectory_mae_db"], 5)
        self.assertEqual(same["peak_agreement"], 1)
        self.assertLess(octave["peak_agreement"], .1)

    def test_invalid_audio_fails_explicitly(self) -> None:
        with self.assertRaises(ValueError):
            score(self.low, np.zeros_like(self.low), aligned=True)
        with self.assertRaises(ValueError):
            score(self.low[:, :100], self.low, aligned=False)

    def test_blind_audio_uses_common_headroom_not_different_peak_limits(self) -> None:
        impulse = np.zeros_like(self.low)
        impulse[:, 0] = 1
        result = level_match({"sine": self.low, "impulse": impulse})
        self.assertAlmostEqual(float(np.mean(result["sine"]**2)),
                               float(np.mean(result["impulse"]**2)), delta=1e-12)
        self.assertLessEqual(float(np.max(abs(result["impulse"]))), .900000001)
        self.assertEqual(result["impulse"].shape, self.low.shape)

    def test_aggregate_excludes_missing_pairs_and_keeps_cluster_count(self) -> None:
        rows = [
            {"cluster": "x", "scores": {"a": {"peak_agreement": .5},
                                       "b": {"peak_agreement": .7}}},
            {"cluster": "x", "scores": {"a": {"peak_agreement": .8},
                                       "b": {"peak_agreement": .6}}},
            {"cluster": "y", "scores": {"a": {"peak_agreement": .7}}},
        ]
        result = aggregate(rows, "a", "b")[0]
        self.assertEqual(result["delta"]["n"], 2)
        self.assertEqual(result["delta"]["clusters"], 1)
        self.assertEqual(result["wins"], 1)
