import unittest

import numpy as np

from tests.test_vocal_fx import echo
from vocal_fx import RATE, SCHEMA, analyze, features, preset_fields
from vocal_fx_refinement import (
    dry_ratio,
    harmony_histogram_scores,
    quantisation,
    spectral_envelope,
)


class VocalFXRefinementTests(unittest.TestCase):
    def test_long_term_ratio_responds_to_treble_boost_without_level_dependence(self) -> None:
        t = np.arange(2 * RATE) / RATE
        low = np.sin(2 * np.pi * 600 * t)
        high = .2 * np.sin(2 * np.pi * 5500 * t)
        dry = spectral_envelope(np.stack([low + high] * 2))
        wet = spectral_envelope(np.stack([.1 * (low + 2 * high)] * 2))
        prior = {"inputs": ["ltas_400_mean"], "outputs": ["ltas_5000_mean"],
                 "center": [0.], "intercept": [dry["ltas_5000_mean"]],
                 "coefficients": [[0.]]}
        self.assertAlmostEqual(dry_ratio(wet, prior)["ratio_ltas_5000_mean"], 6.0206,
                               delta=.05)

    def test_grid_statistics_distinguish_fractional_pitch(self) -> None:
        t = np.arange(2 * RATE) / RATE
        for midi, expected in ((57., 1.), (57.3, 0.)):
            hz = 440 * 2**((midi - 69) / 12)
            signal = sum(np.sin(2 * np.pi * hz * h * t) / h for h in (1, 2, 3))
            f = quantisation(np.stack([signal] * 2))
            self.assertAlmostEqual(f["grid_1280_stable_within6"], expected, delta=.05)

    def test_known_scale_degree_histogram_tracks_moving_third(self) -> None:
        # C major: C->E, D->F, E->G, F->A, G->B, A->C, B->D.
        pitches = [0, 2, 4, 5, 7, 9, 11]
        steps = [4, 3, 3, 4, 4, 3, 3]
        hist = np.zeros((12, 49))
        hist[pitches, np.asarray(steps) + 24] = 1 / len(pitches)
        f = harmony_histogram_scores(hist, 0)
        self.assertAlmostEqual(f["hist_1_2"], 1.)
        self.assertGreater(f["hist_1_2_change"], .4)
        self.assertLess(f["hist_0_3"], .6)
        self.assertLess(harmony_histogram_scores(hist, 1)["hist_1_2"], 1.)
        self.assertAlmostEqual(harmony_histogram_scores(hist, None)["hist_1_2"], 1.)
        self.assertAlmostEqual(harmony_histogram_scores(hist, 9, "minor")["hist_1_2"], 1.)

    def test_known_minor_and_shelf_cutoff_reach_preset_fields(self) -> None:
        prediction = {"harmony": 1., "harmony_scale": 1., "harmony_interval": 2.,
                      "eq": 1., "eq_tilt_db": -8., "eq_shelf_hz": 6500.}
        fields = preset_fields(prediction, key=9, key_mode="minor")
        self.assertEqual(fields["parameters.scale"], "2")
        self.assertEqual(fields["parameters.key"], "0")
        self.assertEqual(fields["voicePair1.voice1Interval"], "2")
        self.assertEqual(fields["EQBandHighShelf.EQFrequency"], "6500")
        self.assertEqual(fields["EQBandHighShelf.EQGain"], "-8")

    def test_versioned_calibration_preserves_baseline_head_and_presets(self) -> None:
        audio = echo()
        base = {"schema": SCHEMA, "features": sorted(features(audio)),
                "targets": {"delay": [[[-2, 0, -1, -1, .8]]],
                            "delay_ms": [[[-2, 0, -1, -1, 300]]],
                            "tune": [[[-2, 0, -1, -1, .1]]]},
                "thresholds": {"delay": .7, "tune": .5}}
        model = {
            "schema": 4, "base": base, "thresholds": base["thresholds"],
            "dry_prior": {"inputs": ["ltas_400_mean"], "outputs": ["ltas_5000_mean"],
                          "center": [0.], "intercept": [0.], "coefficients": [[0.]]},
            "heads": {"tune": {"features": ["grid_1280_stable_within6"],
                               "center": [0.], "scale": [1.], "weights": [0.],
                               "intercept": .85, "range": [0., 1.], "method": "ridge-10"}},
            "harmony_known": {"enabled": False}, "harmony_unknown": {"enabled": False},
        }
        old, new = analyze(audio, base), analyze(audio, model)
        self.assertEqual(new["schema"], 4)
        self.assertEqual(old["estimates"]["delay_ms"], new["estimates"]["delay_ms"])
        self.assertEqual(new["mantra_fields"]["delayTime"], "300")
        self.assertFalse(old["presence"]["tune"])
        self.assertTrue(new["presence"]["tune"])
        self.assertIn("measured-calibrated", new["parameter_methods"]["tune"])
        self.assertFalse(old["measurements"].keys() >= new["measurements"].keys())


if __name__ == "__main__":
    unittest.main()
