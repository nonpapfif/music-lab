"""Test the regression gate without any installed models or external dataset."""

import json
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

import accuracy_suite as suite
from accuracy.alias_cases import normalized, xml_semantics
from accuracy.core import MOVED, Context, aggregate, digest, identity, load, regressions, write
from accuracy.refresh import (
    adopt_refresh,
    baseline_changes,
    invariant_failures,
    master_entry,
    validate_inventory,
)
from accuracy.studio_cases import chords, invalid_keyboard_span, invalid_string_shape
from accuracy.tone_cases import guitar_numeric_metrics


class RegressionGateTest(unittest.TestCase):
    def test_named_minifreak_physical_span_is_checked_independently(self):
        for setup in ({"model": "Arturia MiniFreak"}, {"equipment": " minifreak "}):
            self.assertFalse(invalid_keyboard_span([48, 84], setup))
            self.assertFalse(invalid_keyboard_span([49, 84], setup))
            self.assertTrue(invalid_keyboard_span([49, 85], setup))
            self.assertTrue(invalid_keyboard_span([45, 73], setup))
            self.assertTrue(invalid_keyboard_span([48, 85], setup))
            self.assertFalse(invalid_keyboard_span([], setup))
        self.assertFalse(invalid_keyboard_span([48, 85], {"model": "Piano"}))

    def test_synth_panel_scores_gate_the_automatic_route_and_paired_metrics(self):
        from accuracy.synth_panel_cases import panel_metrics

        basic = {
            stage: {"precision": 0.4, "recall": 0.5, "f1": 0.45} for stage in ("onset", "offset")
        }
        specialist = {
            stage: {"precision": 0.8, "recall": 0.7, "f1": 0.75} for stage in ("onset", "offset")
        }
        expected = panel_metrics(basic, specialist, True)
        self.assertEqual(expected["off/onset_f1"], 0.45)
        self.assertEqual(expected["on/offset_f1"], 0.75)
        self.assertAlmostEqual(expected["gain/offset_f1"], 0.30)
        actual = panel_metrics(basic, basic, False)
        rows = [{"cohort": "clean/lead", "id": "one", "expected": expected, "actual": actual}]
        self.assertTrue(regressions(aggregate(rows), {}))
        self.assertIn("route_equal", invariant_failures("synth-panel", rows)[0])

    def test_parent_injection_exit_distinguishes_misses_and_worker_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            data, assets = root / "data", root / "assets"
            data.mkdir()
            assets.mkdir()
            lock = root / "lock.json"
            write(lock, {"data": str(data), "assets": str(assets), "baseline_commit": "base"})
            args = types.SimpleNamespace(
                data=data,
                assets=assets,
                inventory=False,
                full=False,
                refresh_baseline=False,
                inject=True,
                heavy=False,
                area=["chords", "score-loss"],
            )
            for second_exit, second_failures, expected in (
                (1, ["regression"], 1),
                (2, [], 2),
                (1, None, 2),
                (1, [], 2),
            ):
                with self.subTest(second_exit=second_exit, second_failures=second_failures):

                    def run(
                        command, second_exit=second_exit, second_failures=second_failures, **kwargs
                    ):
                        area = command[command.index("--worker") + 1]
                        dest = Path(command[command.index("--output") + 1])
                        code, failures = (
                            (1, ["regression"])
                            if area == "chords"
                            else (second_exit, second_failures)
                        )
                        if failures is not None:
                            write(dest / "result.json", {"injected": True, "failures": failures})
                        return subprocess.CompletedProcess(command, code)

                    with (
                        patch.object(suite, "LOCK", lock),
                        patch.object(suite, "MODEL_FILES", ()),
                        patch.object(suite.subprocess, "run", side_effect=run),
                        patch.object(suite.subprocess, "check_output", return_value="head"),
                        redirect_stdout(StringIO()),
                    ):
                        self.assertEqual(suite.run(args), expected)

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
            "acoustic.harmony_map": module("acoustic.harmony_map", apply_harmony_map=Mock()),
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
                ctx = ProbeContext(Path("data"), Path("assets"), Path("output"), full=full)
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
        self.assertEqual({x["id"] for x in metric["eligibility_changes"]}, {"lost", "gained"})
        self.assertIn("eligibility changed", regressions({"bass/jaccard": metric}, {})[0])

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
        good = guitar_numeric_metrics(truth, {"delay_ms": 203, "presence_delay": "on"}, tol, family)
        bad = guitar_numeric_metrics(truth, {"delay_ms": 210, "presence_delay": "on"}, tol, family)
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

    def test_refresh_treats_moved_spellings_as_the_same_frozen_entry(self):
        old, new = next(iter(MOVED.items()))
        receipt = {"previous": f"{old}/a/p.json", "previous_sha256": "x", "reason": "r"}
        prior = {
            "files": {f"{old}/a/p.json": "sha", f"{old}/a/q.json": "sha2"},
            "receipt_successors": {f"{old}/a/q.json": receipt},
            "full": [],
            "fast": [],
        }
        fresh = {
            "files": {f"{new}/a/p.json": "sha", f"{new}/a/q.json": "sha2", f"{new}/b": "sha3"},
            "receipt_successors": {f"{new}/a/q.json": {**receipt, "previous": f"{new}/a/p.json"}},
            "full": [],
            "fast": [],
        }
        validate_inventory(prior, fresh)
        changed = {**fresh, "files": {**fresh["files"], f"{new}/a/p.json": "other"}}
        with self.assertRaisesRegex(ValueError, "removed or changed"):
            validate_inventory(prior, changed)
        removed = {**fresh, "files": {k: v for k, v in fresh["files"].items() if "q.json" not in k}}
        with self.assertRaisesRegex(ValueError, "removed or changed"):
            validate_inventory(prior, removed)
        edited = {
            **fresh,
            "receipt_successors": {
                f"{new}/a/q.json": {**receipt, "previous": f"{new}/a/p.json", "reason": "z"}
            },
        }
        with self.assertRaisesRegex(ValueError, "receipt successor changed"):
            validate_inventory(prior, edited)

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

    def test_pr74_printed_schedule_merges_enharmonic_regions(self):
        from accuracy.key_successor import printed_schedule

        module = types.ModuleType("arrangement.score.markings")
        signatures = {
            "C# major": (7, "major"),
            "Db major": (-5, "major"),
            "D# major": (-3, "major"),
            "A minor": (0, "minor"),
        }
        module.key_signature = signatures.__getitem__
        with patch.dict(sys.modules, {module.__name__: module}):
            self.assertEqual(printed_schedule("D# major", [], 8), {"1": "Eb major"})
            self.assertEqual(
                printed_schedule(
                    "C# major", [{"start_bar": 2, "end_bar": 7, "name": "Db major"}], 8
                ),
                {"1": "Db major"},
            )
            self.assertEqual(
                printed_schedule(
                    "D# major", [{"start_bar": 3, "end_bar": 5, "name": "A minor"}], 8
                ),
                {"1": "Eb major", "3": "A minor", "6": "Eb major"},
            )

    def test_pr67_key_successor_only_restores_global_key_in_gaps(self):
        from accuracy.key_successor import differences, effective_schedule

        regions = [
            {"start_bar": 3, "end_bar": 4, "name": "A major"},
            {"start_bar": 6, "end_bar": 7, "name": "B minor"},
        ]
        keys = effective_schedule("B minor", regions, 8)
        self.assertEqual(keys, {"1": "B minor", "3": "A major", "5": "B minor"})
        self.assertEqual(effective_schedule("B minor", [], 8), {"1": "B minor"})
        self.assertEqual(
            effective_schedule(None, regions[:1], 5),
            {"3": "A major", "5": None},
        )
        old = {"keys": {"3": "A major", "5": None}, "unchanged": 42}
        new = {**old, "keys": keys}
        self.assertEqual(
            differences(old, new, ("keys",), "example"),
            {"id": "example", "changes": {"keys": {"previous": old["keys"], "successor": keys}}},
        )

    def test_refresh_reports_and_preserves_reviewed_receipt_successor(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            old_path, new_path = root / "old.json", root / "new.json"
            write(old_path, {"1": None})
            write(new_path, {"1": "B minor"})
            old = Context(root, root, root)
            old.file(old_path)
            old.add("key", "clip", {"key_schedule_equal": 1.0}, dict)
            new = Context(root, root, root)
            new.cases.extend(old.cases)
            change = [{"id": "clip", "changes": {"1": {"previous": None, "successor": "B minor"}}}]
            new.record_successor(old_path, new_path, change, "PR 67")
            prior, successor = old.inventory(), new.inventory()
            validate_inventory(prior, successor)
            with self.assertRaisesRegex(ValueError, "receipt successor changed"):
                validate_inventory(
                    successor, {k: v for k, v in successor.items() if k != "receipt_successors"}
                )
            entries = []
            for label, inventory in (("old", prior), ("new", successor)):
                path = root / label
                path.mkdir()
                write(path / "inventory.json", inventory)
                write(
                    path / "result.json",
                    {
                        "area": "probe",
                        "mode": "full",
                        "injected": False,
                        "refresh": True,
                        "inventory_sha256": digest(path / "inventory.json"),
                        "items": [{**r, "actual": r["expected"]} for r in inventory["full"]],
                    },
                )
                entries.append(
                    {
                        "areas": {
                            "probe": master_entry(
                                "probe", root, path, "master", {"noise": {}, "noise_basis": "fixed"}
                            )
                        }
                    }
                )
            changes = baseline_changes(*entries, root)
            self.assertEqual(changes["probe"]["receipt_successors"], new.receipt_successors)

    def test_raw_bass_is_reported_but_only_folded_metrics_gate(self):
        from accuracy_suite import RAW_BASS_DIAGNOSTICS, gated_metrics

        rows = {
            name: {"expected": 1.0, "actual": 0.0, "expected_n": 1, "actual_n": 1}
            for name in RAW_BASS_DIAGNOSTICS
        }
        folded = "slakh/bass/folded_onset_f1"
        rows[folded] = {"expected": 0.9, "actual": 0.8, "expected_n": 1, "actual_n": 1}
        unrelated = "guitarset/guitar/onset_f1"
        rows[unrelated] = dict(rows[folded])
        self.assertEqual(set(gated_metrics("transcription-gt", rows)), {folded, unrelated})
        self.assertEqual(gated_metrics("tsumugi", rows), rows)

    def test_default_bass_folded_slice_scores_pitch_class_and_timing(self):
        from accuracy.studio_cases import folded_raw_metrics

        reference = [{"pitch": 52, "start": 0.1, "end": 0.8}]
        estimate = [{"pitch": 40, "start": 0.1, "end": 0.8}]
        metrics_module = types.ModuleType("research.transcription_gt.metrics")

        def score(ref, est):
            self.assertEqual(ref, [{"pitch": 4, "start": 0.1, "end": 0.8}])
            if est:
                self.assertEqual(est, ref)
            value = dict.fromkeys(("precision", "recall", "f1"), float(bool(est)))
            return {"onset": value, "offset": value}

        metrics_module.score = score
        with patch.dict(sys.modules, {metrics_module.__name__: metrics_module}):
            expected = folded_raw_metrics(reference, estimate)
            actual = folded_raw_metrics(reference, [])
        self.assertEqual(
            set(expected),
            {
                f"folded_{stage}_{key}"
                for stage in ("onset", "offset")
                for key in ("precision", "recall", "f1")
            },
        )
        self.assertEqual(set(expected.values()), {1.0})
        self.assertEqual(
            len(
                regressions(
                    aggregate(
                        [
                            {
                                "cohort": "slakh/bass",
                                "id": "clip",
                                "expected": expected,
                                "actual": actual,
                            }
                        ]
                    ),
                    {},
                )
            ),
            6,
        )

    def test_bass_folded_metrics_detect_empty_estimate_with_valid_route(self):
        from accuracy.tsumugi_cases import folded_metrics, octave_fold, specialist_metrics

        reference = [{"pitch": 48, "start": 0.0, "end": 1.0}]
        estimate = [{"pitch": 36, "start": 0.0, "end": 1.0}]
        self.assertEqual(octave_fold(reference), octave_fold(estimate))
        self.assertEqual(reference[0]["pitch"], 48)
        metrics_module = types.ModuleType("research.transcription_gt.metrics")

        def score(ref, est):
            self.assertEqual(ref, octave_fold(reference))
            if est:
                self.assertEqual(est, ref)
            value = {"f1": float(bool(est))}
            return {"onset": value, "offset": value}

        metrics_module.score = score
        empty = {"onset": {"f1": 0.0}, "offset": {"f1": 0.0}}
        raw = specialist_metrics(empty, empty, True)
        with patch.dict(sys.modules, {metrics_module.__name__: metrics_module}):
            expected = raw | folded_metrics(reference, [], estimate)
            actual = raw | folded_metrics(reference, [], [])
        failures = regressions(
            aggregate([{"cohort": "bass", "id": "clip", "expected": expected, "actual": actual}]),
            {},
        )
        self.assertEqual(len(failures), 4)
        self.assertTrue(all("folded" in failure for failure in failures))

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
                    "fast": {"metrics": {"arrangement/nonband/f1": {"value": 0.17, "n": 1}}},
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
            self.assertEqual(entry["baseline"]["full"]["metrics"]["chord/seg"]["value"], 0.547685)
            self.assertEqual(entry["noise"]["chord/seg"], 1e-9)
            changes = baseline_changes(
                {"areas": {"probe": prior}}, {"areas": {"probe": entry}}, root
            )
            self.assertEqual(changes["probe"]["full"]["chord/seg"]["previous"]["value"], 0.56)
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

            previous = {"areas": {area: entry(root / "previous", (None, 0.5, None, 1.0))}}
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
            result = adopt_refresh(previous, candidate, root, accepted, lock, sha, accept=True)
            self.assertTrue(result["refresh_adopted"])
            self.assertTrue(result["eligibility_changes_accepted"])
            permanent = json.loads(lock.read_text())
            permanent_entry = permanent["areas"][area]
            self.assertEqual(permanent_entry["baseline"], candidate["areas"][area]["baseline"])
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
            self.assertEqual(json.loads((accepted / "baseline-changes.json").read_text()), changes)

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
            invariant_failures("chords", [{"cohort": "auto", "id": "one", "actual": {"seg": 0.4}}])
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
            self.assertEqual(digest(root / entry["current_receipt"]["path"]), digest(result))
            self.assertEqual(persist_baseline(candidate, root), copied)
            result.write_text('{"score":0}')
            candidate["areas"]["probe"]["current_receipt"]["sha256"] = digest(result)
            with self.assertRaisesRegex(FileExistsError, "Permanent baseline differs"):
                persist_baseline(candidate, root)
            self.assertEqual(load(root / entry["current_receipt"]["path"]), {"score": 1})

    def test_new_coverage_requires_exact_receipt_reproduction(self):
        from accuracy.refresh import new_coverage_failures

        old = {"full": [{"cohort": "probe", "id": "one", "expected": {"historical": 1}}]}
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

    def test_paired_switch_off_gates_on_synthetic_metrics(self):
        from accuracy.guitar_tone_cases import tone_metrics
        from accuracy.live_separation_cases import blend_metrics
        from accuracy.nonband_audio_cases import residual_metrics
        from accuracy.paired_cases import paired_metrics
        from accuracy.structure_cases import METRICS, section_metrics
        from accuracy.synth_pitch_cases import synth_metrics
        from accuracy.tsumugi_cases import specialist_metrics
        from accuracy.vocal_tune_cases import tune_metrics

        def fails(expected, actual):
            self.assertTrue(
                regressions(
                    aggregate(
                        [
                            {
                                "cohort": "probe",
                                "id": "tiny",
                                "expected": expected,
                                "actual": actual,
                            }
                        ]
                    ),
                    {},
                )
            )

        section = {
            "baseline": dict.fromkeys(METRICS, 0.2),
            "candidate": dict.fromkeys(METRICS, 0.8),
        }
        fails(
            section_metrics(section),
            section_metrics({**section, "candidate": section["baseline"]}),
        )
        raw = {
            "transcription": {"nonband": [4, 5, 3], "core": [3, 3, 2]},
            "arrangement": {"nonband_class": [4, 4, 2]},
            "violations": [],
        }
        fails(
            residual_metrics(raw, (4, 7, 2), {"core_matches": 1, "nonband_matches": 0}),
            residual_metrics(raw, (4, 7, 2), {"core_matches": 0, "nonband_matches": 0}),
        )
        prior = {"onset": {"f1": 0.2}, "offset": {"f1": 0.1}}
        best = {"onset": {"f1": 0.7}, "offset": {"f1": 0.4}}
        fails(
            specialist_metrics(prior, best, True),
            specialist_metrics(prior, prior, False),
        )
        base = {"onset_f1": 0.2, "offset_f1": 0.1, "register_mae": 4}
        improved = {"onset_f1": 0.7, "offset_f1": 0.4, "register_mae": 1}
        fails(
            paired_metrics(synth_metrics(base), synth_metrics(improved)),
            paired_metrics(synth_metrics(base), synth_metrics(base)),
        )
        sdr = {"sdr_db": 0.2, "si_sdr_db": 0.3}
        nicer = {"sdr_db": 0.6, "si_sdr_db": 0.7}
        fails(blend_metrics(sdr, nicer, True, True), blend_metrics(sdr, sdr, True, False))
        fails(tone_metrics((0.6, 4), (0.2, 2)), tone_metrics((0.6, 4), (0.6, 4)))
        truth = {"tune": 1, "tune_strength": 0.5}
        fails(
            tune_metrics(truth, {"tune_strength": 0.5}, True, True, True),
            tune_metrics(truth, {"tune_strength": 0.2}, False, True, False),
        )

    def test_probe_rejects_damaged_copied_evidence_without_touching_original(self):
        import song_agent
        from accuracy.song_round2_cases import damage_one_artifact, sealed

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            artifact = root / "artifact.json"
            write(artifact, {"value": 1})
            original = digest(artifact)
            evidence = root / "recording" / "attempt" / "evidence.json"
            evidence.parent.mkdir(parents=True)
            config = {"audio": {"path": "source.wav", "sha256": "fixed"}}
            row = {
                "id": "recording/attempt",
                "step": "recording",
                "source_path": "source.wav",
                "source_sha256": "fixed",
                "status": "complete",
                "artifacts": [song_agent.file_record(artifact)],
            }
            song_agent.save_evidence(evidence, row)
            self.assertEqual(sealed(evidence, config), 1)
            self.assertEqual(damage_one_artifact(evidence, config, root / "copy"), 0)
            self.assertEqual(digest(artifact), original)

    def test_live_release_switch_runs_both_arms_on_same_admissions(self):
        from accuracy.live_release_cases import replay_release

        release = types.ModuleType("acoustic.note_release")
        release.guitar_release_input = lambda x: x
        media = types.ModuleType("acoustic.media")
        media.decode = lambda p: [1]
        evaluator = types.ModuleType("research.live_transcription_release")
        evaluator.evaluated = lambda row, notes: {
            "onset": {"f1": 1.0},
            "offset": {"f1": float(notes[0].end == 1.0)},
        }

        def predict(x, *, family, guitar_baseline):
            old = types.SimpleNamespace(pitch=60, start=0, score=1, end=0.5)
            guitar_baseline.append(old)
            if release.guitar_release_input(x) is None:
                return [old]
            return [types.SimpleNamespace(pitch=60, start=0, score=1, end=1.0)]

        model = types.SimpleNamespace(predict=predict)
        row = {"audio": "tiny.wav", "condition": "live"}
        acoustic = types.ModuleType("acoustic")
        acoustic.note_release = release
        acoustic.media = media
        with patch.dict(
            sys.modules,
            {
                "acoustic": acoustic,
                "acoustic.note_release": release,
                "acoustic.media": media,
                "research.live_transcription_release": evaluator,
            },
        ):
            good = replay_release(row, model, False)
            disabled = replay_release(row, model, True)
        self.assertEqual(good["gain/offset_f1"], 1)
        self.assertEqual(disabled["gain/offset_f1"], 0)
        self.assertEqual(good["notes_admitted_equal"], disabled["notes_admitted_equal"])

    def test_guitar_mix_probe_disables_verified_provenance_route(self):
        from accuracy.guitar_mix_cases import replay_mix

        stem = types.ModuleType("stem_transcription")
        stem.sw_guitar_stems = lambda _bundle: {"guitar": "sha"}

        def transcribe(manifest, recording, labels, output, method, checkpoint):
            output.mkdir(parents=True)
            enabled = bool(stem.sw_guitar_stems({}))
            write(
                output / "notes.json",
                {
                    "notes": [
                        {
                            "pitch": 60 if enabled else 61,
                            "start_seconds": 0,
                            "end_seconds": 1,
                        }
                    ]
                },
            )
            write(
                output / "manifest.json",
                {"layers": [{"notes": {"path": "notes.json"}, "guitar_from_mix": enabled}]},
            )
            return output / "manifest.json"

        stem.transcribe_stems = transcribe
        scorer = types.ModuleType("research.transcription_gt.metrics")
        scorer.score = lambda ref, notes: {
            k: {"f1": float(notes[0]["pitch"] == 60)} for k in ("onset", "offset")
        }
        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(
                sys.modules,
                {
                    "stem_transcription": stem,
                    "research.transcription_gt.metrics": scorer,
                },
            ),
        ):
            root = Path(d)
            row = {"reference": [{"pitch": 60, "start": 0, "end": 1}]}
            good = replay_mix(row, root / "manifest", root / "good", root / "model", False)
            off = replay_mix(row, root / "manifest", root / "off", root / "model", True)
            self.assertEqual(good["gain/onset_f1"], 1)
            self.assertEqual(off["gain/onset_f1"], 0)
            self.assertEqual(off["route_equal"], 0)

    def test_guitar_technique_written_mark_probe_loses_reference_hit(self):
        from accuracy.guitar_technique_cases import pm_metrics

        scorer = types.ModuleType("research.guitar_technique")
        scorer.count = lambda item, marks, kind, tolerance: {
            "tp": int(bool(marks)),
            "fp": 0,
            "fn": int(not marks),
        }
        mark = {"pitch": 60, "start": 0.2, "kinds": ["palm_mute"]}
        with patch.dict(sys.modules, {"research.guitar_technique": scorer}):
            good = pm_metrics({}, [mark], [mark], False, True)
            disabled = pm_metrics({}, [], [mark], False, True)
        self.assertEqual(good["on/tp"], 1)
        self.assertEqual(disabled["on/tp"], 0)
        self.assertTrue(
            regressions(
                aggregate(
                    [
                        {
                            "cohort": "strict",
                            "id": "tiny",
                            "expected": good,
                            "actual": disabled,
                        }
                    ]
                ),
                {},
            )
        )

    def test_guitar_detail_switch_reverts_the_numeric_estimator(self):
        from accuracy.guitar_detail_cases import detail_replay

        module = types.ModuleType("research.guitar_fx_round3")
        module.measure = lambda row: row
        module.compare = lambda row, old, detail: {
            "v2": {"x": 0.0},
            "detail": {"x": 1.0},
        }
        with (
            patch.dict(sys.modules, {"research.guitar_fx_round3": module}),
            patch(
                "accuracy.guitar_detail_cases.detail_metrics",
                side_effect=lambda truth, pred: {"negative_mae/x": -abs(truth["x"] - pred["x"])},
            ),
        ):
            row = {"truth": {"x": 1.0}, "features": [0.0]}
            good = detail_replay(row, {}, {}, False)
            off = detail_replay(row, {}, {}, True)
        self.assertEqual(good["gain/negative_mae_x"], 1)
        self.assertEqual(off["gain/negative_mae_x"], 0)

    def test_synth_route_checks_actual_matcher_receipt_not_just_model_score(self):
        from accuracy.synth_route_cases import ranker_route_metrics

        presets = [Path("a.native"), Path("b.native")]

        def report(method, score, source):
            return {
                "factory_ranking": {"method": method, "config_sha256": "fixed"},
                "factory_candidates": [{"ranking_score": v} for v in score],
                "selected_source": {"source": source},
            }

        good = ranker_route_metrics(
            report("separated_ranker_v1", [0.9, 0.1], "b.native"),
            presets,
            [0.9, 0.1],
            "fixed",
        )
        off = ranker_route_metrics(
            report("baseline_v1", [0.1, 0.9], "a.native"), presets, [0.9, 0.1], "fixed"
        )
        self.assertEqual(good["scores_equal"], 1)
        self.assertEqual(off["route_method_equal"], 0)
        self.assertEqual(off["scores_equal"], 0)
        self.assertEqual(off["winner_equal"], 0)


if __name__ == "__main__":
    unittest.main()
