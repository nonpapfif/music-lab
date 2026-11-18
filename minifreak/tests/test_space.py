import unittest

import numpy as np

from minifreak_lab.space import cluster, distances, explain, vectorize


class SpaceTests(unittest.TestCase):
    def test_categories_do_not_have_an_order(self) -> None:
        vectors, _ = vectorize([{"Osc1_Type": label} for label in ("FM", "Wave", "Modal")])
        distance = distances(vectors)
        self.assertAlmostEqual(distance[0, 1], distance[0, 2])
        self.assertAlmostEqual(distance[0, 1], distance[1, 2])

    def test_disabled_effect_controls_do_not_change_distance(self) -> None:
        values = [
            {"FX1_Enable": "Off", "FX1_Type": "Delay", "FX1_Param1": 0.2},
            {"FX1_Enable": "Off", "FX1_Type": "Reverb", "FX1_Param1": 0.9},
        ]
        vectors, _ = vectorize(values)
        np.testing.assert_array_equal(vectors[0], vectors[1])
        values[1]["FX1_Enable"] = "On"
        vectors, _ = vectorize(values)
        self.assertGreater(distances(vectors)[0, 1], 0)

    def test_zero_depth_routes_and_inactive_lfo_rates_are_ignored(self) -> None:
        values = [
            {
                "Mx_AssignDot_0": 0.5,
                "Mx_ColId_0": 0.56,
                "LFO1_SyncEn": "On",
                "LFO1_Rate": 0.1,
                "LFO1_RateSync": "1/4",
            },
            {
                "Mx_AssignDot_0": 0.5,
                "Mx_ColId_0": 0.63,
                "LFO1_SyncEn": "On",
                "LFO1_Rate": 0.9,
                "LFO1_RateSync": "1/4",
            },
        ]
        vectors, _ = vectorize(values)
        np.testing.assert_array_equal(vectors[0], vectors[1])

    def test_model_context_and_explanations_preserve_full_distance(self) -> None:
        values = [
            {"Osc1_Type": "FM", "Osc1_Param1": 0.8, "Vcf_Cutoff": 0.1},
            {"Osc1_Type": "Wave", "Osc1_Param1": 0.8, "Vcf_Cutoff": 0.9},
        ]
        vectors, features = vectorize(values)
        detail = explain(vectors[0], vectors[1], features, *values)
        self.assertAlmostEqual(detail["distance"], distances(vectors)[0, 1])
        self.assertAlmostEqual(sum(p["share"] for p in detail["parameters"]), 1)
        self.assertAlmostEqual(
            sum(detail["group_squared_contributions"].values()), detail["squared_distance"]
        )
        parameter = next(p for p in detail["parameters"] if p["parameter"] == "Osc1_Param1")
        self.assertGreater(parameter["squared_contribution"], 0)
        self.assertEqual(parameter["left_context"], "FM")

    def test_clustering_is_complete_deterministic_and_follows_distances(self) -> None:
        vectors = np.array([[0.0], [0.1], [0.9], [1.0]])
        matrix = distances(vectors)
        self.assertEqual(cluster(matrix, 2), [[0, 1], [2, 3]])
        np.testing.assert_allclose(matrix, matrix.T)
        np.testing.assert_array_equal(np.diag(matrix), np.zeros(4))
