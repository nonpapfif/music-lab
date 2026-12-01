import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from minifreak_lab.experiments import (
    DEFAULT_LIBRARY,
    PROJECT,
    checked_plan,
    checked_state,
    compare_ranges,
    freeze,
    metric_range,
    sha,
    summarize,
)


class CalibrationTests(unittest.TestCase):
    def test_plan_has_exact_unique_cases_and_one_control_per_variant(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            with patch(
                "minifreak_lab.experiments.plugin_identity",
                return_value={"version": "4.0.2.6369"},
            ):
                path = freeze(DEFAULT_LIBRARY, PROJECT / "recipes", Path(folder) / "plan")
            plan = checked_plan(path)
            ids = {case["id"] for case in plan["cases"]}
            self.assertEqual(len(plan["cases"]), 192)
            self.assertEqual(len(ids), 192)
            self.assertEqual(plan["maximum_worker_seconds"], 192 * 60)
            for family, states in plan["states"].items():
                base = checked_state(path, states["baseline"])
                for state, record in states.items():
                    preset = checked_state(path, record)
                    self.assertEqual(
                        {k: v for k, v in preset.values.items() if v != base.values[k]},
                        plan["protocol"]["states"][state],
                    )
                    self.assertEqual(preset.values.keys(), base.values.keys())
                    for note in plan["families"][family]["notes"]:
                        self.assertTrue(
                            all(
                                f"{family}-{state}-n{note}-r{repeat}" in ids for repeat in (1, 2, 3)
                            )
                        )
                for key, stem in (
                    ("Vcf_Cutoff", "cutoff"),
                    ("Env_Attack", "attack"),
                    ("Env_Release", "release"),
                ):
                    self.assertEqual(
                        len(
                            {
                                checked_state(path, states[state]).values[key]
                                for state in ("baseline", f"{stem}_low", f"{stem}_high")
                            }
                        ),
                        3,
                    )
            row = {
                "case": plan["cases"][0],
                "plan_sha256": sha(path),
                "status": "timeout",
            }
            summary = summarize(path, plan, [row])
            self.assertEqual(summary["status_counts"]["timeout"], 1)
            self.assertEqual(summary["status_counts"]["missing"], 191)
            self.assertEqual(sum(summary["status_counts"].values()), 192)
            self.assertEqual(summary["comparisons"]["bass"]["cutoff_low"]["status"], "inconclusive")
            with self.assertRaises(ValueError):
                summarize(path, plan, [row, row])

    def test_ranges_require_every_repeat_and_strict_disjointness(self) -> None:
        def rows(*values: float) -> list[dict[str, Any]]:
            return [
                {"status": "ok", "metrics": {"x": {"status": "ok", "value": val}}} for val in values
            ]

        baseline = metric_range(rows(1, 2, 3), "x", 3)
        self.assertIsNone(compare_ranges(baseline, metric_range(rows(3, 4, 5), "x", 3)))
        self.assertIsNone(compare_ranges(baseline, metric_range(rows(4, 5), "x", 3)))
        self.assertEqual(compare_ranges(baseline, metric_range(rows(4, 5, 6), "x", 3)), "higher")
        failed: list[dict[str, Any]] = [
            *rows(4, 5),
            {"status": "preview_clip", "metrics": {"x": {"value": 6}}},
        ]
        result = metric_range(failed, "x", 3)
        self.assertEqual(result["valid"], 2)
        self.assertEqual(result["planned"], 3)
        self.assertFalse(result["complete"])
