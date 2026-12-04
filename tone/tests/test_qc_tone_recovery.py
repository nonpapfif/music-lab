from __future__ import annotations

import unittest

import numpy as np

from guitar_tone_features import GROUPS, Profile
from research.qc_tone_recovery import (
    WEIGHTS,
    learned_weights,
    prediction,
    ridge,
    unique_amps,
)
from research.qc_tone_recovery_au import search_result
from research.qc_tone_recovery_transfer import spectral_cdf


class RecoveryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = [
            {"id": "a1", "amp": "a", "point": "low", "dials": {"gain": 2.}, "cab": "x"},
            {"id": "a2", "amp": "a", "point": "low", "dials": {"gain": 2.}, "cab": "x"},
            {"id": "b1", "amp": "b", "point": "high", "dials": {"gain": 8.}, "cab": "y"},
            {"id": "b2", "amp": "b", "point": "high", "dials": {"gain": 8.}, "cab": "y"},
        ]
        self.features = {
            name: {g: np.array([v, v]) for g in GROUPS}
            for name, v in (("a1", .0), ("a2", .1), ("b1", 2.), ("b2", 2.1))
        }

    def test_lookup_never_creates_heldout_amp(self) -> None:
        query: Profile = self.features["a1"]
        result = prediction(query, {"amp": "held"}, self.rows, self.features, WEIGHTS)
        self.assertEqual(result["top"], ["a", "b"])
        self.assertIsNone(result["known_amp_dials"])
        self.assertEqual(unique_amps(self.rows), ["a", "b"])

    def test_weights_and_ridge_use_only_train_argument(self) -> None:
        weights = learned_weights(self.rows, self.features)
        query = self.features["b1"]
        before = ridge(self.rows, self.features, query, "gain")
        self.features["held"] = {g: np.array([1e9, -1e9]) for g in GROUPS}
        self.assertEqual(weights, learned_weights(self.rows, self.features))
        self.assertEqual(before, ridge(self.rows, self.features, query, "gain"))
        self.assertGreater(before, 5.)

    def test_top_three_are_distinct_and_final_setting_first(self) -> None:
        trace = [{"settings": {"amp": amp, "gain": 40.}, "loss": loss}
                 for amp, loss in (("Clean", .1), ("Clean", .2), ("Crunch", .3),
                                   ("Lead", .4), ("Rhythm", .5))]
        result = search_result(trace, "v1", "Brit 2203",
                               {"amp": "Lead", "gain": 50.})
        self.assertEqual(result["ported_top"], ["Nolly Lead", "Nolly Clean", "Nolly Crunch"])
        self.assertEqual(result["known_amp_nominal_dials"], {"gain": 4.})

    def test_transport_level_invariance(self) -> None:
        x = np.sin(np.arange(48000)*2*np.pi*440/48000)[None, :].astype(np.float32)
        np.testing.assert_allclose(spectral_cdf(x), spectral_cdf(x*.25), atol=1e-10)


if __name__ == "__main__":
    unittest.main()
