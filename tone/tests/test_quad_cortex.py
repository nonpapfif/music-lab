import json
import os
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from typing import Any
from unittest.mock import patch

from quad_cortex.qc_catalog import describe_chain, load_catalog
from quad_cortex.qc_control import apply_native_qc, main, read_qc_driver_result
from quad_cortex.qc_recipes import guitar_chains

ROOT = Path(__file__).resolve().parents[1]


def assets() -> list[dict[str, Any]]:
    return guitar_chains("Crunch", {"gain": "medium"}, 0.1, 8.0, None)


def report() -> dict[str, Any]:
    return {"channel": "QC", "assets": assets(), "hardware_verified": False}


def result(slot: str) -> dict[str, Any]:
    return {
        "status": "verified",
        "presets": [{
            "name": "Crunch", "slot": slot, "setlist": "My Presets",
            "input": "In 1", "output": "Multi Out", "verified": True,
            "blocks": [
                {"name": b.get("cortex_control_name", b["name"]), "settings": b["settings"]}
                for b in assets()[0]["blocks"]
            ],
        }],
    }


class QuadCortexTests(unittest.TestCase):
    def test_catalog_recipe_and_report(self) -> None:
        chain = assets()[0]
        self.assertGreater(len(load_catalog()), 600)
        self.assertEqual([b["name"] for b in chain["blocks"]],
                         ["Brit 2203", "212 Zila Fatboy V30 '02"])
        self.assertEqual(chain["blocks"][0]["settings"],
                         {"Gain": 4.9, "Treble": 5.2, "Bass": 4.6})
        self.assertEqual(chain["settings_scale"], "knob_position_0_to_10")
        self.assertFalse(chain["device_parameter_ranges_verified"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chain.md"
            describe_chain(path, [chain])
            self.assertIn("Brit 2203", path.read_text())
            self.assertIn("212 Zila Fatboy V30 02 (M)", path.read_text())

    def test_apply_refuses_implicit_and_protected_slots_before_subprocess(self) -> None:
        with patch("quad_cortex.qc_control.subprocess.run") as launch:
            for slots, via, allow in [
                ([], "2F", None), (["7A"], "2F", None), (["2F"], "7A", None),
                (["4A"], "2F", None), (["2F"], "4A", None),
                (["7A"], "2F", "7B"), (["2F"], "2F", None),
                (["2F", "2F"], "2G", None), (["07A"], "2F", "7A"),
            ]:
                with self.subTest(slots=slots, via=via, allow=allow):
                    with self.assertRaises(ValueError):
                        apply_native_qc(Path("unused"), Path("unused"),
                                        slots=slots, verify_via=via, allow_reference=allow)
            launch.assert_not_called()

    def test_apply_explicit_slot_preserves_report_and_rejects_wrong_result(self) -> None:
        for slot, returned, allow, verified in [
            ("2F", "2F", None, True), ("7A", "7A", "7A", True),
            ("2F", "7A", None, False),
        ]:
            with self.subTest(slot=slot, returned=returned), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "Generation.json"
                path.write_text(json.dumps(report()))
                response = subprocess.CompletedProcess([], 0, json.dumps(result(returned)), "")
                with (
                    patch("quad_cortex.qc_control._require_native_apply_ready", create=True),
                    patch("quad_cortex.qc_control.subprocess.run", return_value=response) as run,
                ):
                    apply_native_qc(path.parent, Path("fake-driver"), slots=[slot],
                                    verify_via="2G", allow_reference=allow)
                command = ["fake-driver", "--report", str(path.resolve()),
                           "--safety-protocol", "vacancy-v1",
                           "--slot", slot, "--verify-via", "2G"]
                if allow:
                    command.extend(["--allow-reference", allow])
                self.assertEqual(run.call_args.args[0], command)
                saved = json.loads(path.read_text())
                self.assertEqual(saved["hardware_verified"], verified)
                self.assertEqual(saved["assets"], json.loads(json.dumps(assets())))
                self.assertEqual(
                    saved["native_qc"]["status"], "verified" if verified else "unknown"
                )

    def test_result_validation_rejects_incorrect_knob(self) -> None:
        response = result("2F")
        response["presets"][0]["blocks"][0]["settings"]["Gain"] = 7
        with self.assertRaisesRegex(ValueError, "knob value"):
            read_qc_driver_result(
                subprocess.CompletedProcess([], 0, json.dumps(response)), assets(), ["2F"]
            )

    def test_apply_cli_requires_literal_single_use_options(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            (output / "Generation.json").write_text(json.dumps(report()))
            common = ["qc_control", "apply", str(output), "--slot", "7A", "--driver", "fake"]
            response = subprocess.CompletedProcess([], 0, json.dumps(result("7A")), "")
            for flags in [
                ["--verify-via", "2G", "--a", "7A"],
                ["--verify-via", "bogus", "--verify-via", "2G", "--allow-reference", "7A"],
                ["--verify-via", "2G", "--allow-reference", "7A", "--allow-reference", "7A"],
                ["--verify-via", "2G", "--allow-reference", "7A", "--driver", "other"],
            ]:
                with self.subTest(flags=flags), patch("sys.argv", common + flags):
                    with patch(
                        "quad_cortex.qc_control.subprocess.run", return_value=response
                    ) as launch:
                        with self.assertRaises(SystemExit) as error:
                            main()
                        self.assertEqual(error.exception.code, 2)
                        launch.assert_not_called()
            with patch("sys.argv", common + ["--verify-via", "2G", "--allow-reference", "7A"]):
                with (
                    patch("quad_cortex.qc_control._require_native_apply_ready", create=True),
                    patch("quad_cortex.qc_control.subprocess.run", return_value=response) as launch,
                ):
                    main()
                    self.assertEqual(launch.call_args.args[0][-2:], ["--allow-reference", "7A"])

    def test_apply_stops_before_any_helper_until_vacancy_is_implemented(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Generation.json"
            path.write_text(json.dumps(report()))
            before = path.read_bytes()
            response = subprocess.CompletedProcess([], 0, json.dumps(result("2F")), "")
            with patch("quad_cortex.qc_control.subprocess.run", return_value=response) as launch:
                with self.assertRaisesRegex(ValueError, "disabled until independent slot vacancy"):
                    apply_native_qc(path.parent, Path("old-helper"), slots=["2F"], verify_via="2G")
                launch.assert_not_called()
            self.assertEqual(path.read_bytes(), before)

    def test_overlapping_apply_cannot_replace_first_receipt(self) -> None:
        first_entered, second_arrived = Event(), Event()
        release_first, release_second = Event(), Event()

        def fake_run(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
            if not first_entered.is_set():
                first_entered.set()
                if not release_first.wait(5):
                    raise AssertionError("First fake subprocess was not released.")
                return subprocess.CompletedProcess([], 0, json.dumps(result("2F")), "")
            second_arrived.set()
            if not release_second.wait(5):
                raise AssertionError("Second fake subprocess was not released.")
            return subprocess.CompletedProcess(
                [], 1, json.dumps({"status": "failed", "presets": []}), ""
            )

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Generation.json"
            path.write_text(json.dumps(report()))
            lock = path.with_name(".Generation.json.qc.lock")
            with (
                patch("quad_cortex.qc_control._require_native_apply_ready", create=True),
                patch("quad_cortex.qc_control.subprocess.run", side_effect=fake_run) as launch,
                ThreadPoolExecutor(max_workers=2) as pool,
            ):
                first = pool.submit(
                    apply_native_qc, path.parent, Path("fake"), slots=["2F"], verify_via="2G"
                )
                try:
                    self.assertTrue(first_entered.wait(5))
                    inode = lock.stat().st_ino if lock.exists() else None
                    second = pool.submit(
                        apply_native_qc, path.parent, Path("fake"), slots=["2F"], verify_via="2G"
                    )
                    second.add_done_callback(lambda _: second_arrived.set())
                    self.assertTrue(second_arrived.wait(5))
                    release_first.set()
                    first.result(timeout=5)
                    saved = path.read_bytes()
                    release_second.set()
                    error = second.exception(timeout=5)
                    self.assertEqual(path.read_bytes(), saved)
                    self.assertIsInstance(error, ValueError)
                    self.assertIn("in progress", str(error))
                    self.assertEqual(launch.call_count, 1)
                    self.assertEqual(lock.stat().st_ino, inode)
                    self.assertTrue(json.loads(saved)["hardware_verified"])
                    with self.assertRaisesRegex(ValueError, "reconciled"):
                        apply_native_qc(path.parent, Path("fake"), slots=["2F"], verify_via="2G")
                    self.assertEqual(launch.call_count, 1)
                finally:
                    release_first.set()
                    release_second.set()

    def test_retry_preserves_existing_and_uncertain_saves(self) -> None:
        for prior in [
            {"status": "partial", "presets": result("2F")["presets"]},
            {"status": "save_unconfirmed", "presets": [], "pending_preset": result("2F")},
            {"status": "unknown", "presets": []},
        ]:
            with self.subTest(prior=prior), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "Generation.json"
                path.write_text(json.dumps({**report(), "native_qc": prior}))
                before = path.read_bytes()
                failure = subprocess.CompletedProcess(
                    [], 1, json.dumps({"status": "failed", "presets": []}), ""
                )
                with patch("quad_cortex.qc_control.subprocess.run", return_value=failure) as run:
                    with self.assertRaisesRegex(ValueError, "reconciled"):
                        apply_native_qc(path.parent, Path("fake"), slots=["2F"], verify_via="2G")
                    run.assert_not_called()
                self.assertEqual(path.read_bytes(), before)

    def test_help_and_result_validation_do_not_require_catalog_setup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            generation, receipt = path / "Generation.json", path / "result.json"
            generation.write_text(json.dumps(report()))
            receipt.write_text(json.dumps(result("2F")))
            environment = {**os.environ, "QC_SETUP": str(path / "missing.json")}
            for args in [["--help"], ["validate-result", str(generation), str(receipt)]]:
                with self.subTest(args=args):
                    run = subprocess.run(
                        [sys.executable, "-m", "quad_cortex.qc_control", *args],
                        env=environment, cwd=ROOT, capture_output=True, text=True,
                    )
                    self.assertEqual(run.returncode, 0, run.stderr)


class QuadCortexNativeArgumentTests(unittest.TestCase):
    helpers: Path
    report: Path

    @classmethod
    def setUpClass(cls) -> None:
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.helpers = Path(directory.name)
        subprocess.run(
            [str(ROOT / "quad_cortex/build-helpers.command"), str(cls.helpers)],
            check=True, capture_output=True, text=True,
        )
        cls.report = cls.helpers / "Generation.json"
        cls.report.write_text(json.dumps(report()))

    def test_driver_offline_validation(self) -> None:
        driver = str(self.helpers / "cortex-driver")
        for flags, expected in [
            ([], 1), (["--slot", "2F"], 1),
            (["--slot", "7A", "--verify-via", "2G"], 1),
            (["--slot", "2F", "--verify-via", "7A"], 1),
            (["--slot", "4A", "--verify-via", "2G"], 1),
            (["--slot", "2F", "--verify-via", "4A"], 1),
            (["--slot", "7A", "--verify-via", "2G", "--allow-reference", "7B"], 1),
            (["--slot", "7A", "--verify-via", "2G", "--allow-reference", "7A"], 0),
            (["--slot", "2F", "--verify-via", "7A", "--allow-reference", "7A"], 0),
            (["--slot", "2F", "--verify-via", "2G"], 0),
            (["--slot", "2F", "--slot", "2H", "--verify-via", "2G"], 1),
            (["--slot", "2F", "--verify-via", "2F"], 1),
        ]:
            with self.subTest(flags=flags):
                run = subprocess.run([driver, "--validate", str(self.report),
                                      "--safety-protocol", "vacancy-v1", *flags],
                                     capture_output=True, text=True)
                self.assertEqual(run.returncode, expected, run.stderr)
        # A nonexistent report prevents app access even if argument validation regresses.
        for flags in [[], ["--slot", "7A", "--verify-via", "2G"],
                      ["--slot", "2F", "--verify-via", "7A"]]:
            run = subprocess.run([driver, "--report", str(self.helpers / "missing.json"),
                                  "--safety-protocol", "vacancy-v1", *flags],
                                 capture_output=True, text=True)
            self.assertEqual(run.returncode, 1)
            self.assertIn("Explicit distinct slots", run.stderr)

    def test_driver_requires_exact_safety_protocol(self) -> None:
        command = [str(self.helpers / "cortex-driver"), "--validate", str(self.report),
                   "--slot", "2F", "--verify-via", "2G"]
        for flags, expected in [
            ([], 1),
            (["--safety-protocol", "unknown"], 1),
            (["--safety-protocol", "vacancy-v1", "--safety-protocol", "vacancy-v1"], 1),
            (["--safety-protocol", "vacancy-v1"], 0),
        ]:
            with self.subTest(flags=flags):
                run = subprocess.run(command + flags, capture_output=True, text=True)
                self.assertEqual(run.returncode, expected, run.stderr)

    def test_hardware_verified_requires_json_false(self) -> None:
        for value, expected in [(False, 0), (0, 1), (0.0, 1), (True, 1), (None, 1), ("false", 1)]:
            with self.subTest(value=value):
                path = self.helpers / "strict-bool.json"
                path.write_text(json.dumps({**report(), "hardware_verified": value}))
                command = [
                    str(self.helpers / "cortex-driver"), "--validate", str(path),
                    "--safety-protocol", "vacancy-v1", "--slot", "2F", "--verify-via", "2G",
                ]
                run = subprocess.run(command, capture_output=True, text=True)
                self.assertEqual(run.returncode, expected, run.stderr)

    def test_recall_offline_slot_and_scene_validation(self) -> None:
        recall = str(self.helpers / "qc-recall")
        for flags, expected, output in [
            ([], 2, ""), (["7A"], 2, ""), (["7A", "--allow-reference", "7B"], 2, ""),
            (["7A", "--allow-reference", "7A"], 0, "msb=0 lsb=1 program=48 scene=-1"),
            (["2F"], 0, "msb=0 lsb=1 program=13 scene=-1"),
            (["17A", "--scene", "C"], 0, "msb=1 lsb=1 program=0 scene=2"),
            (["32H"], 0, "msb=1 lsb=1 program=127 scene=-1"),
            (["07A"], 2, ""), (["33A"], 2, ""), (["2F", "--scene", "I"], 2, ""),
        ]:
            with self.subTest(flags=flags):
                run = subprocess.run([recall, *flags, "--bank-scheme", "standard-8", "--validate"],
                                     capture_output=True, text=True)
                self.assertEqual(run.returncode, expected, run.stderr)
                self.assertIn(output, run.stdout)

    def test_recall_requires_standard_scheme_and_protects_hybrid_alias(self) -> None:
        recall = str(self.helpers / "qc-recall")
        for flags, expected, output in [
            (["4A"], 2, ""),
            (["2F"], 2, ""),
            (["7A", "--bank-scheme", "hybrid-4"], 2, ""),
            (["4A", "--bank-scheme", "standard-8"], 2, ""),
            (["4A", "--bank-scheme", "standard-8", "--allow-reference", "7A"], 0, "program=24"),
            (["2F", "--bank-scheme", "standard-8"], 0, "program=13"),
        ]:
            with self.subTest(flags=flags):
                run = subprocess.run([recall, *flags, "--validate"], capture_output=True, text=True)
                self.assertEqual(run.returncode, expected, run.stderr)
                self.assertIn(output, run.stdout)

    def test_validate_rejects_unrepresentable_knobs_and_short_device_names(self) -> None:
        driver = str(self.helpers / "cortex-driver")
        for name, gain, expected in [("A", 4.9, 1), ("Crunch", 1.25, 1), ("Crunch", 1.24, 0)]:
            with self.subTest(name=name, gain=gain):
                document = report()
                document["assets"][0]["name"] = name
                document["assets"][0]["blocks"][0]["settings"]["Gain"] = gain
                path = self.helpers / "representable.json"
                path.write_text(json.dumps(document))
                run = subprocess.run(
                    [driver, "--validate", str(path), "--safety-protocol", "vacancy-v1",
                     "--slot", "2F", "--verify-via", "2G"],
                    capture_output=True, text=True,
                )
                self.assertEqual(run.returncode, expected, run.stderr)

    def test_validate_refuses_report_with_saved_records(self) -> None:
        path = self.helpers / "prior.json"
        path.write_text(json.dumps({
            **report(), "native_qc": {"status": "partial", "presets": result("2F")["presets"]}
        }))
        run = subprocess.run(
            [str(self.helpers / "cortex-driver"), "--validate", str(path),
             "--safety-protocol", "vacancy-v1", "--slot", "2F", "--verify-via", "2G"],
            capture_output=True, text=True,
        )
        self.assertEqual(run.returncode, 1)
        self.assertIn("reconciled", run.stderr)

    def test_synthetic_save_rows_and_bank_display(self) -> None:
        executable = self.helpers / "qc-safety-tests"
        subprocess.run(
            ["xcrun", "swiftc", "-parse-as-library", str(ROOT / "quad_cortex/qc-safety.swift"),
             str(ROOT / "tests/qc_safety_tests.swift"), "-o", str(executable)],
            check=True, capture_output=True, text=True,
        )
        subprocess.run([str(executable)], check=True, capture_output=True, text=True)

    def test_fake_sender_captures_the_actual_midi_packet(self) -> None:
        executable = self.helpers / "qc-midi-tests"
        subprocess.run(
            ["xcrun", "clang", "-I", str(ROOT / "quad_cortex"),
             str(ROOT / "tests/qc_midi_tests.c"), "-framework", "CoreMIDI",
             "-framework", "CoreFoundation", "-o", str(executable)],
            check=True, capture_output=True, text=True,
        )
        subprocess.run([str(executable)], check=True, capture_output=True, text=True)
