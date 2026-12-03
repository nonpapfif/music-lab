"""Test the regression gate without any installed models or external dataset."""

import json
import tempfile
import unittest
from pathlib import Path

from accuracy.alias_cases import normalized, xml_semantics
from accuracy.core import Context, aggregate, identity, regressions


class RegressionGateTest(unittest.TestCase):
    def test_alias_normalization_preserves_nonlabel_evidence(self):
        actual = {
            "id": "lead-guitar-1",
            "instrument": "lead-guitar",
            "evidence": "estimated lead-guitar, 0.000-2.000s",
            "base_role": "harmony",
            "cells": [[64], []],
            "program": 0,
        }
        expected = normalized(actual, "lead-guitar", "guitar")
        self.assertEqual(expected["id"], "guitar-1")
        self.assertEqual(expected["base_role"], "harmony")
        self.assertEqual(expected["program"], 0)
        self.assertEqual(expected["cells"], [[64], []])

    def test_alias_xml_removes_only_source_label_cue(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            canonical = p / "canonical.xml"
            alias = p / "alias.xml"
            cue = "<direction><direction-type><words>Arranged from: organ</words></direction-type></direction>"
            mark = "<direction><direction-type><words>Switch to keys</words></direction-type></direction>"
            canonical.write_text(f"<measure>{mark}<note/></measure>")
            alias.write_text(f"<measure>{cue}{mark}<note/></measure>")
            reference = xml_semantics(canonical, "keys", "keys")
            self.assertEqual(xml_semantics(alias, "organ", "keys"), reference)
            alias.write_text(f"<measure>{cue}<note/></measure>")
            self.assertNotEqual(xml_semantics(alias, "organ", "keys"), reference)

    def test_only_measured_direction_and_noise_are_allowed(self):
        rows = [
            {
                "cohort": "guitar",
                "id": "a",
                "expected": {"onset_f1": 0.8, "negative_mae": -0.2},
                "actual": {"onset_f1": 0.79, "negative_mae": -0.3},
            }
        ]
        metrics = aggregate(rows)
        failures = regressions(metrics, {"guitar/onset_f1": 0.011})
        self.assertEqual(len(failures), 1)
        self.assertIn("negative_mae", failures[0])

    def test_losses_cannot_be_hidden_by_missing_measurements(self):
        row = {"cohort": "tab", "id": "one", "expected": {"accuracy": 0.7}}
        with self.assertRaisesRegex(ValueError, "Missing metric"):
            aggregate([dict(row, actual={})])
        with self.assertRaisesRegex(ValueError, "Nonfinite metric"):
            aggregate([dict(row, actual={"accuracy": float("nan")})])
        failures = regressions(aggregate([dict(row, actual={"accuracy": None})]), {})
        self.assertTrue(any("scored count" in f for f in failures))

    def test_recording_spread_is_not_a_noise_allowance(self):
        rows = [
            {"cohort": "guitar", "id": "a", "expected": {"f1": 0.2}, "actual": {"f1": 0.1}},
            {"cohort": "guitar", "id": "b", "expected": {"f1": 0.8}, "actual": {"f1": 0.7}},
        ]
        metric = aggregate(rows)["guitar/f1"]
        self.assertAlmostEqual(metric["expected_population_sd"], 0.3)
        self.assertAlmostEqual(metric["actual_population_sd"], 0.3)
        self.assertTrue(regressions({"guitar/f1": metric}, {}))

    def test_confusion_counts_reproduce_macro_components(self):
        rows = []
        for i, (key, expected, actual) in enumerate(
            (("positive", 1, 1), ("positive", 1, 0), ("negative", 1, 1), ("negative", 0, 0))
        ):
            target = key + "/delay"
            rows.append(
                {
                    "cohort": "vocal",
                    "id": str(i),
                    "expected": {target: expected},
                    "actual": {target: actual},
                }
            )
        metrics = aggregate(rows)
        self.assertAlmostEqual(metrics["vocal/f1/delay"]["expected"], 0.8)
        self.assertAlmostEqual(metrics["vocal/f1/delay"]["actual"], 0.5)
        self.assertAlmostEqual(metrics["vocal/balanced/delay"]["actual"], 0.5)
        self.assertTrue(regressions(metrics, {}))

    def test_undefined_positive_class_stays_in_macro_f1(self):
        rows = [
            {
                "cohort": "fx",
                "id": "dry",
                "expected": {"negative/tune": 1},
                "actual": {"negative/tune": 1},
            }
        ]
        metrics = aggregate(rows)
        self.assertEqual(metrics["fx/f1/tune"]["actual"], 0)
        self.assertEqual(metrics["fx/macro_f1"]["actual"], 0)
        self.assertEqual(metrics["fx/macro_balanced"]["actual"], 1)

    def test_fast_subset_is_stable_and_full_preserves_every_id(self):
        p = Path(".")
        ctx = Context(p, p, p)
        ids = [str(i) for i in range(10)]
        for i in ids:
            ctx.add("guitar", i, {"f1": 1}, lambda: {"f1": 1})
        ctx.add("guitar", "full-only", {"f1": 1}, lambda: {"f1": 1}, quick=False)
        self.assertEqual(len(ctx.selected(False)), 3)
        self.assertEqual(len(ctx.selected(True)), 11)
        sampled = identity(ctx.selected(False))
        ctx.cases.reverse()
        self.assertEqual(identity(ctx.selected(False)), sampled)
        ctx.add("guitar", "0", {"f1": 1}, lambda: {"f1": 1})
        with self.assertRaisesRegex(ValueError, "Duplicate case ID"):
            ctx.selected(True)

    def test_actual_input_and_case_identity_are_frozen(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            source = p / "input.json"
            source.write_text(json.dumps({"truth": 42}))
            ctx = Context(p, p, p)
            ctx.add("key", "one", {"accuracy": 1}, lambda: {"accuracy": 1}, [(source, None)])
            frozen = ctx.inventory()
            replay = Context(p, p, p, frozen)
            replay.add("key", "one", {"accuracy": 1}, lambda: {"accuracy": 1}, [(source, None)])
            self.assertFalse(regressions(aggregate(replay.run()), {}))
            source.write_text(json.dumps({"truth": 43}))
            replay = Context(p, p, p, frozen)
            replay.cases = ctx.cases.copy()
            with self.assertRaisesRegex(ValueError, "Frozen input"):
                replay.run()
            replay.cases.clear()
            with self.assertRaisesRegex(ValueError, "case identities"):
                replay.run()

    def test_current_master_receipt_does_not_erase_historical_expected(self):
        p = Path(".")
        ctx = Context(p, p, p)
        ctx.add("song-agent", "clip", {"f1": 0.5}, lambda: {"f1": 0.6})
        frozen = ctx.inventory()
        frozen["current_items"] = {("song-agent", "clip"): {"f1": 0.6}}
        replay = Context(p, p, p, frozen)
        replay.cases.extend(ctx.cases)
        row = replay.run()[0]
        self.assertEqual(row["historical_expected"], {"f1": 0.5})
        self.assertEqual(row["expected"], {"f1": 0.6})
        self.assertFalse(regressions(aggregate([row]), {}))


if __name__ == "__main__":
    unittest.main()
