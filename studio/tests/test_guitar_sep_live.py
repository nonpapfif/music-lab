import unittest
from typing import Any

import numpy as np

from research import guitar_sep_live as live


def rows(deltas: dict[str, list[float]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    count = len(next(iter(deltas.values())))
    for index in range(count):
        base = {metric: 5.0 for metric in live.METRICS}
        trial = {metric: 5.0 + deltas.get(metric, [0.0] * count)[index] for metric in live.METRICS}
        result.append(
            {
                "track": f"T{index}",
                "cohort": "round2c",
                "codec": "aac" if index % 2 else "opus",
                "synth_active": bool(index % 3),
                "scores": {"guitar": {"sw": base, "cand": trial}},
            }
        )
    return result


class GateTest(unittest.TestCase):
    def test_passes_when_both_not_worse_and_one_better(self) -> None:
        data = rows({"sdr_db": [0.5, 0.6, 0.4, 0.7, 0.5, 0.6], "si_sdr_db": [0.0] * 6})
        result = live.report(data, "cand")
        self.assertTrue(result["gate"]["passes"])
        self.assertEqual(result["gate"]["better"], ["sdr_db"])

    def test_fails_when_one_metric_is_worse(self) -> None:
        data = rows({"sdr_db": [-0.2] * 6, "si_sdr_db": [2.0, 1.5, 1.8, 2.2, 1.9, 2.1]})
        result = live.report(data, "cand")
        self.assertFalse(result["gate"]["not_worse"])
        self.assertFalse(result["gate"]["passes"])

    def test_bonferroni_interval_is_wider_than_95(self) -> None:
        deltas = np.array([0.1, -0.3, 0.4, 0.2, -0.1, 0.5, 0.0, 0.3])
        narrow = live.interval(deltas, 0.95)
        wide = live.interval(deltas, live.BONFERRONI_LEVEL)
        self.assertLessEqual(wide[0], narrow[0])
        self.assertGreaterEqual(wide[1], narrow[1])

    def test_strata_cover_cohort_codec_and_synth(self) -> None:
        data = rows({"sdr_db": [0.1] * 6, "si_sdr_db": [0.1] * 6})
        strata = live.report(data, "cand")["strata"]
        self.assertEqual(set(strata), {"round2c", "aac", "opus", "synth", "no-synth"})


if __name__ == "__main__":
    unittest.main()
