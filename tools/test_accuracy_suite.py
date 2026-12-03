"""Test the regression gate without any installed models or external dataset."""

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from accuracy.alias_cases import normalized, xml_semantics
from accuracy.core import Context, aggregate, digest, identity, load, regressions, write
from accuracy.refresh import (
    adopt_refresh,
    baseline_changes,
    invariant_failures,
    master_entry,
    validate_inventory,
)
from accuracy.studio_cases import chords, invalid_string_shape
from accuracy.tone_cases import guitar_numeric_metrics


class RegressionGateTest(unittest.TestCase):
    def test_full_and_fast_chord_cases_use_the_same_current_raw_analyzer(self):
        item = {
            "id": "raw-probe",
            "split": "test",
            "audio": "mix.wav",
            "audio_sha256": "audio-hash",
            "annotation": "label.lab",
            "annotation_sha256": "label-hash",
            "stems": {"other": "other.wav"},
            "reference": [],
        }
        old = dict.fromkeys(("root", "majmin", "sevenths", "seg"), 0.8)
        current = dict.fromkeys(old, 0.4)

        class ProbeContext(Context):
            def read(self, path):
                name = path.name
                if name.endswith("manifest.json"):
                    return [item]
                if name == "rows.json":
                    return [{"id": item["id"], "candidate": old}]
                if name == "selection.json":
                    return {}
                return []

            def file(self, path, expected=None):
                return Path(path)

        def module(name, **attributes):
            value = types.ModuleType(name)
            value.__dict__.update(attributes)
            return value

        def analyze(_audio, _output, *, backend, steps_per_beat, stems):
            self.assertEqual(stems, {"other": Path("other.wav")})
            return {
                "mix_sha256": item["audio_sha256"],
                "steps_per_beat": steps_per_beat,
                "requested_backend": backend,
                "note_model_status": "ready",
                "duration_seconds": 1.0,
            }

        raw = Mock(side_effect=analyze)
        modules = {
            "numpy": module("numpy", asarray=lambda x: x),
            "acoustic": module("acoustic"),
            "acoustic.analyzer": module(
                "acoustic.analyzer",
                AudioAnalyzer=lambda: types.SimpleNamespace(analyze=raw),
            ),
            "acoustic.harmony_map": module(
                "acoustic.harmony_map", apply_harmony_map=Mock()
            ),
            "research": module("research"),
            "research.chord_accuracy": module(
                "research.chord_accuracy",
                adjusted_reference=lambda x, _: x,
                markings=lambda x: x,
                metrics=lambda _reference, _estimated: current,
            ),
            "research.chord_tuning": module(
                "research.chord_tuning", evaluate=Mock(), load_items=Mock()
            ),
        }
        with patch.dict(sys.modules, modules):
            for full in (False, True):
                ctx = ProbeContext(
                    Path("data"), Path("assets"), Path("output"), full=full
                )
                chords(ctx)
                case = next(c for c in ctx.selected(full) if c.cohort == "slakh-auto4")
                actual = case.evaluate()
                self.assertEqual(actual, current)
                rows = [
                    {
                        "cohort": case.cohort,
                        "id": case.id,
                        "expected": case.expected,
                        "actual": actual,
                    }
                ]
                self.assertEqual(len(regressions(aggregate(rows), {})), 4)
        self.assertEqual(raw.call_count, 2)
        self.assertEqual(raw.call_args_list[0], raw.call_args_list[1])

    def test_conditional_eligibility_cannot_move_between_recordings(self):
        rows = [
            {
                "cohort": "bass",
                "id": "lost",
                "expected": {"jaccard": 0.5},
                "actual": {"jaccard": None},
            },
            {
                "cohort": "bass",
                "id": "gained",
                "expected": {"jaccard": None},
                "actual": {"jaccard": 0.5},
            },
            {
                "cohort": "bass",
                "id": "retained",
                "expected": {"jaccard": 1.0},
                "actual": {"jaccard": 1.0},
            },
        ]
        metric = aggregate(rows)["bass/jaccard"]
        self.assertEqual(metric["expected_n"], metric["actual_n"])
        self.assertEqual(metric["expected"], metric["actual"])
        self.assertEqual(
            {x["id"] for x in metric["eligibility_changes"]}, {"lost", "gained"}
        )
        self.assertIn(
            "eligibility changed", regressions({"bass/jaccard": metric}, {})[0]
        )

    def test_bass_fret_guard_checks_pitch_string_range_and_count(self):
        tuning = (43, 38, 33, 28)
        self.assertFalse(invalid_string_shape([40], [[2, 2]], tuning, 24))
        for shape in ([[2, 99]], [[2, 3]], [[0, 12]], [[5, 12]], [[2, -1]], []):
            with self.subTest(shape=shape):
                self.assertTrue(invalid_string_shape([40], shape, tuning, 24))
        self.assertTrue(invalid_string_shape([40, 42], [[2, 2], [2, 4]], tuning, 24))

    def test_fx_numeric_regression_inside_tolerance_is_detected(self):
        truth = {"delay_ms": 202, "presence_delay": "on"}
        tol = {"delay_ms": 30}
        family = {"delay_ms": ("delay", ("on",))}
        good = guitar_numeric_metrics(
            truth, {"delay_ms": 203, "presence_delay": "on"}, tol, family
        )
        bad = guitar_numeric_metrics(
            truth, {"delay_ms": 210, "presence_delay": "on"}, tol, family
        )
        self.assertEqual(good["within/delay_ms"], bad["within/delay_ms"])
        self.assertEqual(good["joint/delay_ms"], bad["joint/delay_ms"])
        rows = [{"cohort": "au", "id": "delay", "expected": good, "actual": bad}]
        self.assertEqual(len(regressions(aggregate(rows), {})), 1)
        self.assertIn("negative_mae", regressions(aggregate(rows), {})[0])
        wrong_family = guitar_numeric_metrics(
            truth, {"delay_ms": 203, "presence_delay": "none"}, tol, family
        )
        self.assertEqual(wrong_family["joint/delay_ms"], 0)
        missing = guitar_numeric_metrics(truth, {}, tol, family)
        self.assertIsNone(missing["negative_mae/delay_ms"])
        self.assertEqual(missing["predicted/delay_ms"], 0)

    def test_refresh_only_adds_coverage_and_retains_historical_truth(self):
        original = {
            "files": {"wave": "sha"},
            "full": [{"cohort": "tab", "id": "di", "expected": {"f1": 0.5}}],
        }
        expanded = {
            "files": {"wave": "sha", "mic": "sha2"},
            "full": [
                {"cohort": "tab", "id": "di", "expected": {"f1": 0.5, "mae": -1}},
                {"cohort": "mic", "id": "new", "expected": {"f1": 0.7}},
            ],
        }
        original["fast"] = original["full"]
        expanded["fast"] = expanded["full"]
        validate_inventory(original, expanded)
        with self.assertRaisesRegex(ValueError, "fast case removed"):
            validate_inventory(original, {**expanded, "fast": expanded["full"][1:]})
        with self.assertRaisesRegex(ValueError, "removed or changed"):
            validate_inventory(expanded, original)
        with self.assertRaisesRegex(ValueError, "case removed"):
            validate_inventory(original, {**expanded, "full": expanded["full"][1:]})
        with self.assertRaisesRegex(ValueError, "Historical case metric changed"):
            validate_inventory(
                original,
                {
                    **expanded,
                    "full": [{"cohort": "tab", "id": "di", "expected": {"f1": 0.6}}],
                },
            )

    def test_refresh_pins_gain_and_current_raw_tradeoff_without_weakening_noise(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            dest = root / "run"
            dest.mkdir()
            old = [
                {"cohort": "arrangement", "id": "a", "expected": {"nonband/f1": 0.17}},
                {"cohort": "chord", "id": "b", "expected": {"seg": 0.56}},
            ]
            inv = {"files": {}, "fast": old[:1], "full": old}
            write(dest / "inventory.json", inv)
            actual = [{"nonband/f1": 0.244625}, {"seg": 0.547685}]
            rows = [dict(row, actual=value) for row, value in zip(old, actual)]
            record = {
                "area": "probe",
                "mode": "full",
                "injected": False,
                "refresh": True,
                "inventory_sha256": digest(dest / "inventory.json"),
                "items": rows,
            }
            write(dest / "result.json", record)
            prior = {
                "inventory": "run/inventory.json",
                "sha256": digest(dest / "inventory.json"),
                "noise": {"arrangement/nonband/f1": 1e-9},
                "noise_basis": "fixed",
                "baseline": {
                    "fast": {
                        "metrics": {"arrangement/nonband/f1": {"value": 0.17, "n": 1}}
                    },
                    "full": {
                        "metrics": {
                            "arrangement/nonband/f1": {"value": 0.17, "n": 1},
                            "chord/seg": {"value": 0.56, "n": 1},
                        }
                    },
                },
            }
            entry = master_entry("probe", root, dest, "new-master", prior)
            self.assertEqual(
                entry["baseline"]["fast"]["metrics"]["arrangement/nonband/f1"]["value"],
                0.244625,
            )
            self.assertEqual(
                entry["baseline"]["full"]["metrics"]["chord/seg"]["value"], 0.547685
            )
            self.assertEqual(entry["noise"]["chord/seg"], 1e-9)
            changes = baseline_changes(
                {"areas": {"probe": prior}}, {"areas": {"probe": entry}}, root
            )
            self.assertEqual(
                changes["probe"]["full"]["chord/seg"]["previous"]["value"], 0.56
            )
            self.assertEqual(len(changes["probe"]["item_metric_changes"]), 2)
            reverted = [
                {
                    "cohort": "arrangement",
                    "id": "a",
                    "expected": actual[0],
                    "actual": old[0]["expected"],
                }
            ]
            self.assertTrue(regressions(aggregate(reverted), entry["noise"]))

    def test_refresh_rejects_reviewers_two_full_only_conditional_case_swap(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            area, cohort, metric = "score-loss", "bass", "band-live/chord_jaccard"
            lost, gained = "slakh-Track02069-S11", "slakh-Track02037-S00"
            # The historical values intentionally differ from the previously adopted
            # receipt. Comparing against history would miss this exact replacement.
            historical = [
                {"cohort": cohort, "id": name, "expected": {metric: value}}
                for name, value in (
                    ("fast-case", None),
                    (lost, None),
                    (gained, 0.5),
                    ("retained", 1.0),
                )
            ]
            inv = {"files": {}, "fast": historical[:1], "full": historical}
            self.assertTrue({lost, gained}.isdisjoint({r["id"] for r in inv["fast"]}))
            template = {"noise": {}, "noise_basis": "fixed"}

            def entry(folder, values):
                folder.mkdir()
                write(folder / "inventory.json", inv)
                rows = [
                    {**row, "actual": {metric: value}}
                    for row, value in zip(historical, values, strict=True)
                ]
                write(
                    folder / "result.json",
                    {
                        "area": area,
                        "mode": "full",
                        "injected": False,
                        "refresh": True,
                        "invariant_failures": [],
                        "inventory_sha256": digest(folder / "inventory.json"),
                        "items": rows,
                    },
                )
                return master_entry(area, root, folder, "master", template)

            previous = {
                "areas": {area: entry(root / "previous", (None, 0.5, None, 1.0))}
            }
            candidate = {
                "baseline_source_commit": "1234567",
                "areas": {area: entry(root / "new", (None, None, 0.5, 1.0))},
            }
            self.assertEqual(
                previous["areas"][area]["baseline"],
                candidate["areas"][area]["baseline"],
            )
            lock = root / "lock.json"
            write(lock, previous)
            sha = digest(lock)
            rejected = root / "rejected"
            rejected.mkdir()
            result = adopt_refresh(previous, candidate, root, rejected, lock, sha)
            self.assertFalse(result["refresh_adopted"])
            self.assertEqual(result["eligibility_change_count"], 2)
            self.assertEqual(digest(lock), sha)
            changes = json.loads((rejected / "baseline-changes.json").read_text())
            expected = [
                {
                    "cohort": cohort,
                    "id": gained,
                    "metric": metric,
                    "previous": None,
                    "current": 0.5,
                },
                {
                    "cohort": cohort,
                    "id": lost,
                    "metric": metric,
                    "previous": 0.5,
                    "current": None,
                },
            ]
            self.assertEqual(changes, {area: {"eligibility_changes": expected}})
            accepted = root / "accepted"
            accepted.mkdir()
            result = adopt_refresh(
                previous, candidate, root, accepted, lock, sha, accept=True
            )
            self.assertTrue(result["refresh_adopted"])
            self.assertTrue(result["eligibility_changes_accepted"])
            permanent = json.loads(lock.read_text())
            permanent_entry = permanent["areas"][area]
            self.assertEqual(
                permanent_entry["baseline"], candidate["areas"][area]["baseline"]
            )
            self.assertEqual(
                permanent_entry["inventory"],
                f"accuracy-suite/baselines/1234567/{area}/inventory.json",
            )
            self.assertEqual(
                digest(root / permanent_entry["inventory"]),
                candidate["areas"][area]["sha256"],
            )
            self.assertEqual(
                digest(root / permanent_entry["current_receipt"]["path"]),
                candidate["areas"][area]["current_receipt"]["sha256"],
            )
            self.assertEqual(
                json.loads((accepted / "baseline-changes.json").read_text()), changes
            )

    def test_refresh_reports_item_tradeoffs_and_rejects_aggregate_decreases(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            items = [
                {"cohort": "probe", "id": str(i), "expected": {"accuracy": value}}
                for i, value in enumerate((0.5, 0.5, 0.5))
            ]
            inv = {"files": {}, "fast": items[:1], "full": items}

            def entry(name, values):
                folder = root / name
                folder.mkdir()
                write(folder / "inventory.json", inv)
                write(
                    folder / "result.json",
                    {
                        "area": "probe",
                        "mode": "full",
                        "injected": False,
                        "refresh": True,
                        "inventory_sha256": digest(folder / "inventory.json"),
                        "items": [
                            {**row, "actual": {"accuracy": value}}
                            for row, value in zip(items, values, strict=True)
                        ],
                    },
                )
                return {
                    "baseline_source_commit": {
                        "old": "dead000",
                        "balanced": "dead001",
                        "decreased": "dead002",
                    }[name],
                    "areas": {
                        "probe": master_entry(
                            "probe",
                            root,
                            folder,
                            "master",
                            {"noise": {}, "noise_basis": "fixed"},
                        )
                    },
                }

            previous = entry("old", (0.5, 0.5, 0.5))
            balanced = entry("balanced", (0.5, 0.25, 0.75))
            decreased = entry("decreased", (0.5, 0.25, 0.5))
            for tag, candidate, accepted, flag in (
                ("balanced-review", balanced, True, False),
                ("rejected-review", decreased, False, False),
                ("accepted-review", decreased, True, True),
            ):
                lock = root / f"{tag}.json"
                write(lock, previous)
                before = digest(lock)
                dest = root / tag
                dest.mkdir()
                result = adopt_refresh(
                    previous,
                    candidate,
                    root,
                    dest,
                    lock,
                    before,
                    accept_value_decreases=flag,
                )
                self.assertEqual(result["refresh_adopted"], accepted)
                self.assertEqual(result["item_value_decrease_count"], 1)
                self.assertEqual(
                    result["aggregate_value_decrease_count"],
                    int(tag != "balanced-review"),
                )
                self.assertEqual(digest(lock) == before, not accepted)
                self.assertEqual(len(result["accepted_value_decreases"]), int(flag))
            stale = {
                **decreased,
                "areas": {
                    "probe": {
                        **decreased["areas"]["probe"],
                        "baseline": previous["areas"]["probe"]["baseline"],
                    }
                },
            }
            lock = root / "stale.json"
            write(lock, previous)
            before = digest(lock)
            dest = root / "stale"
            dest.mkdir()
            result = adopt_refresh(previous, stale, root, dest, lock, before)
            self.assertFalse(result["refresh_adopted"])
            self.assertEqual(result["aggregate_value_decrease_count"], 1)
            self.assertEqual(digest(lock), before)

    def test_refresh_refuses_broken_alias_parity_and_physical_outputs(self):
        self.assertTrue(
            invariant_failures(
                "alias-equivalence",
                [{"cohort": "guitar", "id": "lead", "actual": {"source_midi": 0}}],
            )
        )
        self.assertTrue(
            invariant_failures(
                "song-agent",
                [
                    {
                        "cohort": "arrangement",
                        "id": "one",
                        "actual": {"parity": 0, "physical_violations": -1},
                    }
                ],
            )
        )
        self.assertFalse(
            invariant_failures(
                "chords", [{"cohort": "auto", "id": "one", "actual": {"seg": 0.4}}]
            )
        )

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
            {
                "cohort": "guitar",
                "id": "a",
                "expected": {"f1": 0.2},
                "actual": {"f1": 0.1},
            },
            {
                "cohort": "guitar",
                "id": "b",
                "expected": {"f1": 0.8},
                "actual": {"f1": 0.7},
            },
        ]
        metric = aggregate(rows)["guitar/f1"]
        self.assertAlmostEqual(metric["expected_population_sd"], 0.3)
        self.assertAlmostEqual(metric["actual_population_sd"], 0.3)
        self.assertTrue(regressions({"guitar/f1": metric}, {}))

    def test_confusion_counts_reproduce_macro_components(self):
        rows = []
        for i, (key, expected, actual) in enumerate(
            (
                ("positive", 1, 1),
                ("positive", 1, 0),
                ("negative", 1, 1),
                ("negative", 0, 0),
            )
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
            ctx.add(
                "key", "one", {"accuracy": 1}, lambda: {"accuracy": 1}, [(source, None)]
            )
            frozen = ctx.inventory()
            replay = Context(p, p, p, frozen)
            replay.add(
                "key", "one", {"accuracy": 1}, lambda: {"accuracy": 1}, [(source, None)]
            )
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

    def test_permanent_baseline_receipts_use_exclusive_verified_copies(self):
        from accuracy.refresh import persist_baseline

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            folder = root / "runs"
            folder.mkdir()
            inventory = folder / "inventory.json"
            result = folder / "result.json"
            write(inventory, {"truth": 42})
            write(result, {"score": 1})
            candidate = {
                "baseline_source_commit": "abcdef0",
                "areas": {
                    "probe": {
                        "inventory": str(inventory.relative_to(root)),
                        "sha256": digest(inventory),
                        "current_receipt": {
                            "path": str(result.relative_to(root)),
                            "sha256": digest(result),
                        },
                    }
                },
            }
            copied = persist_baseline(candidate, root)
            entry = copied["areas"]["probe"]
            self.assertEqual(
                entry["inventory"],
                "accuracy-suite/baselines/abcdef0/probe/inventory.json",
            )
            self.assertEqual(digest(root / entry["inventory"]), digest(inventory))
            self.assertEqual(
                digest(root / entry["current_receipt"]["path"]), digest(result)
            )
            self.assertEqual(persist_baseline(candidate, root), copied)
            result.write_text('{"score":0}')
            candidate["areas"]["probe"]["current_receipt"]["sha256"] = digest(result)
            with self.assertRaisesRegex(FileExistsError, "Permanent baseline differs"):
                persist_baseline(candidate, root)
            self.assertEqual(
                load(root / entry["current_receipt"]["path"]), {"score": 1}
            )

    def test_new_coverage_requires_exact_receipt_reproduction(self):
        from accuracy.refresh import new_coverage_failures

        old = {
            "full": [{"cohort": "probe", "id": "one", "expected": {"historical": 1}}]
        }
        row = {
            "cohort": "probe",
            "id": "one",
            "expected": {"historical": 1, "new": 0.5},
            "actual": {"historical": 0.9, "new": 0.5},
        }
        self.assertEqual(new_coverage_failures(old, [row]), [])
        row["actual"]["new"] = 0.5000000001
        self.assertIn("New coverage differs", new_coverage_failures(old, [row])[0])
        self.assertEqual(len(new_coverage_failures(None, [row])), 2)

if __name__ == "__main__":
    unittest.main()
