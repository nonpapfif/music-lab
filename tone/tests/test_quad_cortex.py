import fcntl
import json
import os
import shutil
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


def ready_result(slot: str) -> dict[str, Any]:
    preset = result(slot)["presets"][0]
    preset["verified"] = False
    return {"status": "ready_for_user_save", "stage": "save",
            "presets": [], "pending_preset": preset}


class QuadCortexTests(unittest.TestCase):
    def test_native_cancel_cannot_use_ax_press(self) -> None:
        source = (ROOT / "quad_cortex/cortex-driver.swift").read_text()
        self.assertFalse("kAXPressAction" in source, "AX press does not actuate Cortex Control")
        self.assertEqual(source.count("func closeSaveDialog("), 1)
        self.assertFalse("key(53" in source, "Escape must use the guarded dismissal path")

    def test_native_panel_does_not_eagerly_read_all_bank_frames(self) -> None:
        source = (ROOT / "quad_cortex/cortex-driver.swift").read_text()
        self.assertNotIn("frames: banks.map(\\.frame)", source)
        self.assertIn("frameAt: {", source)

    def test_native_escape_requires_positive_browser_evidence(self) -> None:
        source = (ROOT / "quad_cortex/cortex-driver.swift").read_text()
        self.assertFalse("func saveDialogClosed(" in source, "Absence of Cancel is ambiguous")
        self.assertIn("presetBrowserLayout(try readPresetBrowserTree", source)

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
                ([], "8F", None), (["7A"], "8F", None), (["8F"], "7A", None),
                (["4A"], "8F", None), (["8F"], "4A", None),
                (["7A"], "8F", "7B"), (["8F"], "8F", None),
                (["8F", "8F"], "8G", None), (["07A"], "8F", "7A"),
            ]:
                with self.subTest(slots=slots, via=via, allow=allow):
                    with self.assertRaises(ValueError):
                        apply_native_qc(Path("unused"), Path("unused"),
                                        slots=slots, verify_via=via, allow_reference=allow)
            launch.assert_not_called()

    def test_apply_explicit_slot_preserves_report_and_rejects_wrong_result(self) -> None:
        for slot, returned, allow, valid in [
            ("8F", "8F", None, True), ("7A", "7A", "7A", True),
            ("8F", "7A", None, False),
        ]:
            with self.subTest(slot=slot, returned=returned), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "Generation.json"
                path.write_text(json.dumps(report()))
                response = subprocess.CompletedProcess(
                    [], 0, json.dumps(ready_result(returned)), ""
                )
                with (
                    patch("quad_cortex.qc_control.subprocess.run", return_value=response) as run,
                ):
                    apply_native_qc(path.parent, Path("fake-driver"), slots=[slot],
                                    verify_via="8G", allow_reference=allow)
                (descriptor,) = run.call_args.kwargs["pass_fds"]
                command = ["fake-driver", "--report", str(path.resolve()),
                           "--safety-protocol", "user-save-v1",
                           "--report-lock-fd", str(descriptor),
                           "--slot", slot, "--verify-via", "8G"]
                if allow:
                    command.extend(["--allow-reference", allow])
                self.assertEqual(run.call_args.args[0], command)
                saved = json.loads(path.read_text())
                self.assertFalse(saved["hardware_verified"])
                self.assertEqual(saved["assets"], json.loads(json.dumps(assets())))
                self.assertEqual(
                    saved["native_qc"]["status"], "ready_for_user_save" if valid else "unknown"
                )

    def test_apply_cannot_accept_verified_without_separate_readback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Generation.json"
            path.write_text(json.dumps(report()))
            response = subprocess.CompletedProcess([], 0, json.dumps(result("8F")), "")
            # The offline validator still accepts a verified readback receipt.
            self.assertEqual(read_qc_driver_result(response, assets(), ["8F"]), result("8F"))
            with patch("quad_cortex.qc_control.subprocess.run", return_value=response):
                apply_native_qc(path.parent, Path("fake"), slots=["8F"], verify_via="8G")
            saved = json.loads(path.read_text())
            self.assertFalse(saved["hardware_verified"])
            self.assertEqual(saved["native_qc"]["status"], "unknown")
            self.assertIn("separate readback", saved["native_qc"]["error"])

    def test_ready_for_user_save_receipt_and_cli(self) -> None:
        receipt = ready_result("8F")
        response = subprocess.CompletedProcess([], 0, json.dumps(receipt), "")
        self.assertEqual(read_qc_driver_result(response, assets(), ["8F"]), receipt)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Generation.json"
            path.write_text(json.dumps(report()))
            args = ["qc_control", "apply", tmp, "--driver", "fake", "--slot", "8F",
                    "--verify-via", "8G"]
            with (
                patch("sys.argv", args),
                patch("quad_cortex.qc_control.subprocess.run", return_value=response) as run,
                patch("builtins.print") as output,
            ):
                main()
                output.assert_called_once()
                self.assertIn("8F", output.call_args.args[0])
                self.assertIn("Crunch", output.call_args.args[0])
                saved = json.loads(path.read_text())
                self.assertEqual(saved["native_qc"], receipt)
                self.assertFalse(saved["hardware_verified"])
                before = path.read_bytes()
                with self.assertRaisesRegex(ValueError, "reconciled"):
                    main()
                self.assertEqual(path.read_bytes(), before)
                run.assert_called_once()

    def test_ready_for_user_save_rejects_inconsistent_receipts(self) -> None:
        receipt = ready_result("8F")
        preset = receipt["pending_preset"]
        variants: list[tuple[dict[str, Any], int]] = [
            ({"pending_preset": None}, 0),
            ({"pending_preset": {**preset, "verified": True}}, 0),
            ({"pending_preset": {**preset, "slot": "7H"}}, 0),
            ({"pending_preset": {**preset, "blocks": []}}, 0),
            ({"presets": [preset]}, 0),
            ({"error": "failed check"}, 0),
            ({}, 1),
        ]
        for changes, code in variants:
            with self.subTest(changes=changes, code=code), self.assertRaises(ValueError):
                read_qc_driver_result(
                    subprocess.CompletedProcess([], code, json.dumps({**receipt, **changes})),
                    assets(), ["8F"],
                )

    def test_ready_for_user_save_only_accounts_for_first_requested_asset(self) -> None:
        requested = [*assets(), {**assets()[0], "name": "Second"}]
        receipt = ready_result("8F")
        response = subprocess.CompletedProcess([], 0, json.dumps(receipt), "")
        self.assertEqual(read_qc_driver_result(response, requested, ["8F", "8H"]), receipt)
        receipt["pending_preset"]["name"] = "Second"
        receipt["pending_preset"]["slot"] = "8H"
        with self.assertRaises(ValueError):
            read_qc_driver_result(
                subprocess.CompletedProcess([], 0, json.dumps(receipt)), requested, ["8F", "8H"]
            )

    def test_result_validation_rejects_incorrect_knob(self) -> None:
        response = result("8F")
        response["presets"][0]["blocks"][0]["settings"]["Gain"] = 7
        with self.assertRaisesRegex(ValueError, "knob value"):
            read_qc_driver_result(
                subprocess.CompletedProcess([], 0, json.dumps(response)), assets(), ["8F"]
            )

    def test_apply_cli_requires_literal_single_use_options(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            (output / "Generation.json").write_text(json.dumps(report()))
            common = ["qc_control", "apply", str(output), "--slot", "7A", "--driver", "fake"]
            response = subprocess.CompletedProcess([], 0, json.dumps(ready_result("7A")), "")
            for flags in [
                ["--verify-via", "8G", "--a", "7A"],
                ["--verify-via", "bogus", "--verify-via", "8G", "--allow-reference", "7A"],
                ["--verify-via", "8G", "--allow-reference", "7A", "--allow-reference", "7A"],
                ["--verify-via", "8G", "--allow-reference", "7A", "--driver", "other"],
                ["--verify-via", "8G", "--allow-reference", "7A", "--midi", "1234"],
                ["--verify-via", "8G", "--allow-reference", "7A", "--midi-uid", "01"],
                ["--verify-via", "8G", "--allow-reference", "7A", "--midi-uid", "2147483648"],
                ["--verify-via", "8G", "--allow-reference", "7A",
                 "--midi-uid", "1234", "--midi-uid", "4321"],
                ["--verify-via", "8G", "--allow-reference", "7A",
                 "--allow-bank", "3", "--allow-bank", "3"],
            ]:
                with self.subTest(flags=flags), patch("sys.argv", common + flags):
                    with patch(
                        "quad_cortex.qc_control.subprocess.run", return_value=response
                    ) as launch:
                        with self.assertRaises(SystemExit) as error:
                            main()
                        self.assertEqual(error.exception.code, 2)
                        launch.assert_not_called()
            with patch("sys.argv", common + [
                "--verify-via", "8G", "--allow-reference", "7A", "--midi-uid", "12345",
            ]):
                with (
                    patch("quad_cortex.qc_control.subprocess.run", return_value=response) as launch,
                ):
                    main()
                    self.assertEqual(
                        launch.call_args.args[0][-4:],
                        ["--allow-reference", "7A", "--midi-uid", "12345"],
                    )

    def test_protected_banks_and_midi_uid_forwarding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Generation.json"
            path.write_text(json.dumps(report()))
            failure = subprocess.CompletedProcess(
                [], 1, json.dumps({"status": "failed", "presets": []}), ""
            )
            with patch("quad_cortex.qc_control.subprocess.run", return_value=failure) as launch:
                for slots, via, banks in [
                    (["3A"], "7G", None), (["7H"], "6H", None),
                    (["3A"], "6H", [3]), (["3A"], "7G", [4]),
                    (["7H"], "7G", [7]), (["7H"], "7G", [3, 3]),
                ]:
                    with self.subTest(slots=slots, via=via, banks=banks):
                        with self.assertRaisesRegex(ValueError, "allow-bank"):
                            apply_native_qc(
                                path.parent, Path("fake-driver"), slots=slots,
                                verify_via=via, allow_banks=banks,
                            )
                for uid in [0, 2**31, -(2**31) - 1]:
                    with self.assertRaisesRegex(ValueError, "MIDI UID"):
                        apply_native_qc(
                            path.parent, Path("fake-driver"), slots=["7H"],
                            verify_via="7G", midi_uid=uid,
                        )
                launch.assert_not_called()
                apply_native_qc(
                    path.parent, Path("fake-driver"), slots=["3A"], verify_via="6H",
                    allow_banks=[3, 6], midi_uid=12345,
                )
                self.assertEqual(
                    launch.call_args.args[0][-6:],
                    ["--allow-bank", "3", "--allow-bank", "6", "--midi-uid", "12345"],
                )

    def test_apply_records_driver_refusal_without_marking_hardware_verified(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Generation.json"
            path.write_text(json.dumps(report()))
            failure = {"status": "failed", "presets": [], "error": "Vacancy unavailable."}
            response = subprocess.CompletedProcess([], 1, json.dumps(failure), "")
            with patch("quad_cortex.qc_control.subprocess.run", return_value=response) as launch:
                apply_native_qc(path.parent, Path("fake-driver"), slots=["7H"], verify_via="7G")
                launch.assert_called_once()
            saved = json.loads(path.read_text())
            self.assertFalse(saved["hardware_verified"])
            self.assertEqual(saved["native_qc"], failure)
            self.assertEqual(saved["assets"], json.loads(json.dumps(assets())))

    def test_overlapping_apply_cannot_replace_first_receipt(self) -> None:
        first_entered, second_arrived = Event(), Event()
        release_first, release_second = Event(), Event()

        def fake_run(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
            (descriptor,) = kwargs["pass_fds"]
            self.assertEqual(os.fstat(descriptor).st_ino, lock.stat().st_ino)
            self.assertIn(str(descriptor), args[0])
            if not first_entered.is_set():
                first_entered.set()
                if not release_first.wait(5):
                    raise AssertionError("First fake subprocess was not released.")
                return subprocess.CompletedProcess([], 0, json.dumps(ready_result("8F")), "")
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
                patch("quad_cortex.qc_control.subprocess.run", side_effect=fake_run) as launch,
                ThreadPoolExecutor(max_workers=2) as pool,
            ):
                first = pool.submit(
                    apply_native_qc, path.parent, Path("fake"), slots=["8F"], verify_via="8G"
                )
                try:
                    self.assertTrue(first_entered.wait(5))
                    inode = lock.stat().st_ino if lock.exists() else None
                    second = pool.submit(
                        apply_native_qc, path.parent, Path("fake"), slots=["8F"], verify_via="8G"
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
                    self.assertFalse(json.loads(saved)["hardware_verified"])
                    self.assertEqual(
                        json.loads(saved)["native_qc"]["status"], "ready_for_user_save"
                    )
                    with self.assertRaisesRegex(ValueError, "reconciled"):
                        apply_native_qc(path.parent, Path("fake"), slots=["8F"], verify_via="8G")
                    self.assertEqual(launch.call_count, 1)
                finally:
                    release_first.set()
                    release_second.set()

    def test_retry_preserves_existing_and_uncertain_saves(self) -> None:
        for prior in [
            {"status": "partial", "presets": result("8F")["presets"]},
            {"status": "save_unconfirmed", "presets": [], "pending_preset": result("8F")},
            {"status": "unknown", "presets": []},
            ready_result("8F"),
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
                        apply_native_qc(path.parent, Path("fake"), slots=["8F"], verify_via="8G")
                    run.assert_not_called()
                self.assertEqual(path.read_bytes(), before)

    def test_help_and_result_validation_do_not_require_catalog_setup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            generation, receipt = path / "Generation.json", path / "result.json"
            generation.write_text(json.dumps(report()))
            receipt.write_text(json.dumps(result("8F")))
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

    def test_real_calibration_replay(self) -> None:
        fixture = ROOT / "tests/fixtures/qc-calibration-20261202b"
        command = [str(self.helpers / "cortex-driver"), "--replay-calibration", str(fixture)]
        replay = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(replay.returncode, 0, replay.stdout + replay.stderr)
        for evidence in (
            "PASS save.standardBank",
            "PASS save.selectedMyPresets",
            "PASS save.noGreenBelowSetlist",
            "PASS browser.bank.32.nonOverlapping",
            "PASS browser.standardBank",
            "PASS browser.sidebar.My Presets",
            "EVIDENCE 7H: vacant=Optional(true), selected=Optional(false)",
            "First failing check: none",
        ):
            self.assertIn(evidence, replay.stdout)

    def test_save_stage_replay_with_cab_editor(self) -> None:
        fixture = ROOT / "tests/fixtures/qc-save-stage-20261202"
        with tempfile.TemporaryDirectory() as directory:
            copied = Path(directory) / "calibration"
            shutil.copytree(fixture, copied)
            for dump in ("dialog-axdump.txt", "dialog-axdump-2.txt"):
                with self.subTest(dump=dump):
                    shutil.copyfile(fixture / dump, copied / "dialog-axdump.txt")
                    result = subprocess.run(
                        [str(self.helpers / "cortex-driver"), "--replay-calibration", str(copied)],
                        capture_output=True, text=True, check=False,
                    )
                    # Both the Save As and settled browser receipts expose the editor.
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertIn("PASS save.panelBankTitles", result.stdout)
                    self.assertIn("PASS save.panelBankFrames", result.stdout)
                    self.assertIn("PASS save.nameFieldIdentity", result.stdout)
                    self.assertIn("PASS receipt.nameFieldValueMatch", result.stdout)
                    self.assertIn("PASS save.saveIdentity", result.stdout)
                    self.assertIn("PASS save.standardBank", result.stdout)
                    self.assertIn("PASS save.noGreenBelowSetlist", result.stdout)
                    self.assertIn("PASS browser.bankTitles", result.stdout)
                    self.assertIn("PASS browser.bank.32.nonOverlapping", result.stdout)
                    self.assertIn("PASS browser.standardBank", result.stdout)
                    self.assertIn("PASS browser.sidebar.My Presets", result.stdout)
                    self.assertIn("EVIDENCE 7H: vacant=Optional(true), selected=Optional(true)",
                                  result.stdout)
                    self.assertIn("First failing check: none", result.stdout)

    def test_calibration_replay_reports_duplicate_browser_bank(self) -> None:
        fixture = ROOT / "tests/fixtures/qc-calibration-20261202b"
        with tempfile.TemporaryDirectory() as directory:
            copied = Path(directory) / "calibration"
            shutil.copytree(fixture, copied)
            dump = copied / "browser-axdump.txt"
            data = dump.read_text()
            self.assertEqual(data.count("AXButton [32]"), 1)
            dump.write_text(data.replace("AXButton [32]", "AXButton [31]"))
            result = subprocess.run(
                [str(self.helpers / "cortex-driver"), "--replay-calibration", str(copied)],
                capture_output=True, text=True, check=False,
            )
        self.assertEqual(result.returncode, 1)
        self.assertIn("PASS save.standardBank", result.stdout)
        self.assertIn("First failing check: browser.bankTitles", result.stdout)
        self.assertIn("Save evidence check failed: browser.bankTitles.", result.stderr)

    def test_replay_rejects_moved_and_unowned_bank_buttons(self) -> None:
        def replay_mutation(
            fixture: Path, browser: bool, mutation: str
        ) -> subprocess.CompletedProcess[str]:
            with tempfile.TemporaryDirectory() as directory:
                copied = Path(directory) / "calibration"
                shutil.copytree(fixture, copied)
                dump = copied / ("browser-axdump.txt" if browser else "dialog-axdump.txt")
                lines = dump.read_text().splitlines()
                first = next(i for i, line in enumerate(lines) if "AXButton [1] []" in line)
                second = first + 1
                mic = next((i for i, line in enumerate(lines) if "AXButton [1] [On]" in line), -1)
                self.assertIn("AXButton [2] []", lines[second])
                frames = copied / "frames.json"
                receipt = json.loads(frames.read_text())
                elements = receipt["elements"]
                ids = {
                    index: next(i for i, e in enumerate(elements)
                                if e["role"] == "AXButton" and e["title"] == title
                                and e["value"] == value)
                    for index, title, value in ((first, "1", ""), (second, "2", ""),
                                                (mic, "1", "On")) if index >= 0
                }
                origin = receipt["window"][:2]

                def frame(index: int) -> list[float]:
                    return list(map(float, lines[index].split()[-5:-1]))

                def set_frame(index: int, rect: list[float]) -> None:
                    old = " ".join(lines[index].split()[-5:-1])
                    lines[index] = lines[index].replace(old, " ".join(str(float(v)) for v in rect))
                    if not browser:
                        elements[ids[index]]["frame"] = [
                            rect[0] - origin[0], rect[1] - origin[1], rect[2], rect[3]
                        ]

                a, b = frame(first), frame(second)
                if mutation == "move":
                    set_frame(first, [a[0], a[1] + (2 if browser else 9), *a[2:]])
                elif mutation == "overlap":
                    set_frame(first, b)
                elif mutation == "swap":
                    set_frame(first, b)
                    set_frame(second, a)
                elif mutation == "shrink":
                    set_frame(first, [*a[:2], *([40, 40] if browser else [1, 1])])
                elif mutation in ("mic", "exact-mic"):
                    self.assertGreaterEqual(mic, 0)
                    size = a[2:] if mutation == "exact-mic" else (
                        [40, 40] if browser else frame(mic)[2:]
                    )
                    set_frame(mic, [*a[:2], *size])
                    del lines[first]
                    if not browser:
                        del elements[ids[first]]
                elif mutation == "group":
                    del lines[first - 1]
                    if not browser:
                        del elements[ids[first] - 1]
                elif mutation == "indicator":
                    del lines[first + 4]
                    if not browser:
                        del elements[ids[first] + 4]
                elif mutation == "extra-indicator":
                    lines.insert(first + 71, lines[first + 70])
                    if not browser:
                        elements.insert(ids[first] + 71, elements[ids[first] + 70])
                else:
                    lines[first], lines[second] = lines[second], lines[first]
                    if not browser:
                        i, j = ids[first], ids[second]
                        elements[i], elements[j] = elements[j], elements[i]
                dump.write_text("\n".join(lines) + "\n")
                if not browser:
                    frames.write_text(json.dumps(receipt))
                return subprocess.run(
                    [str(self.helpers / "cortex-driver"), "--replay-calibration", str(copied)],
                    capture_output=True, text=True, check=False,
                )

        for fixture in ("qc-calibration-20261202b", "qc-save-stage-20261202"):
            mutations = ["move", "overlap", "swap", "shrink", "order", "group", "indicator",
                         "extra-indicator"]
            if fixture == "qc-save-stage-20261202":
                mutations += ["mic", "exact-mic"]
            for browser in (False, True):
                for mutation in mutations:
                    with self.subTest(fixture=fixture, browser=browser, mutation=mutation):
                        result = replay_mutation(
                            ROOT / "tests/fixtures" / fixture, browser, mutation
                        )
                        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                        order = mutation in (
                            "order", "group", "indicator", "extra-indicator", "exact-mic"
                        )
                        if browser:
                            expected = "browser.bankOrder" if order else "browser.bank.1.geometry"
                        else:
                            expected = "save.panelBankOrder" if order else "save.panelBankFrames"
                        self.assertIn(f"First failing check: {expected}", result.stdout)

    def test_calibration_rejects_changed_dialog_controls(self) -> None:
        fixture = ROOT / "tests/fixtures/qc-calibration-20261202b"
        for old, new, failure in (
            ("AXButton [Cancel]", "AXButton [Close]", "receipt.dialogDump.cancelIdentity"),
            ("2153.0 428.0 1072.0 100.0", "2153.0 428.0 1072.0 90.0",
             "receipt.dialogDump.nameFieldIdentity"),
            ("3043.0 487.0 69.0 41.0", "3044.0 487.0 69.0 41.0",
             "receipt.cancelFrameMatch"),
            ("2153.0 428.0 1072.0 100.0", "2154.0 428.0 1072.0 100.0",
             "receipt.nameFieldFrameMatch"),
        ):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                copied = Path(directory) / "calibration"
                shutil.copytree(fixture, copied)
                dump = copied / "dialog-axdump.txt"
                data = dump.read_text()
                self.assertEqual(data.count(old), 1)
                dump.write_text(data.replace(old, new))
                result = subprocess.run(
                    [str(self.helpers / "cortex-driver"), "--replay-calibration", str(copied)],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(result.returncode, 1)
                self.assertIn(f"First failing check: {failure}", result.stdout)

    def test_calibration_rejects_zero_bank_frame(self) -> None:
        fixture = ROOT / "tests/fixtures/qc-calibration-20261202b"
        with tempfile.TemporaryDirectory() as directory:
            copied = Path(directory) / "calibration"
            shutil.copytree(fixture, copied)
            dump = copied / "dialog-axdump.txt"
            data = dump.read_text()
            old = "AXButton [1] [] 2369.0 655.0 45.0 45.0"
            self.assertEqual(data.count(old), 1)
            dump.write_text(data.replace(old, "AXButton [1] [] 2369.0 655.0 0.0 45.0"))
            frames = copied / "frames.json"
            receipt = json.loads(frames.read_text())
            bank = next(e for e in receipt["elements"]
                        if e["role"] == "AXButton" and e["title"] == "1")
            bank["frame"][2] = 0
            frames.write_text(json.dumps(receipt))
            result = subprocess.run(
                [str(self.helpers / "cortex-driver"), "--replay-calibration", str(copied)],
                capture_output=True, text=True, check=False,
            )
        self.assertEqual(result.returncode, 1)
        self.assertIn("First failing check: save.panelBankFrames", result.stdout)

    def test_calibration_parse_error_does_not_expose_ax_text(self) -> None:
        fixture = ROOT / "tests/fixtures/qc-calibration-20261202b"
        with tempfile.TemporaryDirectory() as directory:
            copied = Path(directory) / "calibration"
            shutil.copytree(fixture, copied)
            dump = copied / "dialog-axdump.txt"
            data = dump.read_text()
            line = len(data.splitlines()) + 1
            dump.write_text(data + "PRIVATE_TEST_SENTINEL\n")
            result = subprocess.run(
                [str(self.helpers / "cortex-driver"), "--replay-calibration", str(copied)],
                capture_output=True, text=True, check=False,
            )
        self.assertEqual(result.returncode, 1)
        self.assertNotIn("PRIVATE_TEST_SENTINEL", result.stderr)
        self.assertIn(f"Calibration AX parse check failed: dialog-axdump.txt, line {line}.",
                      result.stderr)

    def test_compact_real_calibration_replay(self) -> None:
        fixture = ROOT / "tests/fixtures/qc-calibration-20261202d-1305x958"
        with tempfile.TemporaryDirectory() as directory:
            copied = Path(directory) / "calibration"
            shutil.copytree(fixture, copied)
            for dump in ("dialog-axdump.txt", "dialog-axdump-2.txt"):
                with self.subTest(dump=dump):
                    shutil.copyfile(fixture / dump, copied / "dialog-axdump.txt")
                    result = subprocess.run(
                        [str(self.helpers / "cortex-driver"), "--replay-calibration", str(copied)],
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertIn("PASS browser.standardBank", result.stdout)
                    self.assertIn("EVIDENCE 7H: vacant=Optional(true)", result.stdout)

    def test_replay_rejects_neighboring_window_size(self) -> None:
        fixture = ROOT / "tests/fixtures/qc-calibration-20261202b"
        with tempfile.TemporaryDirectory() as directory:
            copied = Path(directory) / "calibration"
            shutil.copytree(fixture, copied)
            frames = copied / "frames.json"
            data = json.loads(frames.read_text())
            data["window"][2] = 1309
            data["elements"][0]["frame"][2] = 1309
            frames.write_text(json.dumps(data))
            for file in ("dialog-axdump.txt", "browser-axdump.txt"):
                dump = copied / file
                lines = dump.read_text().splitlines()
                self.assertIn("1308.0 960.0", lines[0])
                lines[0] = lines[0].replace("1308.0 960.0", "1309.0 960.0")
                dump.write_text("\n".join(lines) + "\n")
            result = subprocess.run(
                [str(self.helpers / "cortex-driver"), "--replay-calibration", str(copied)],
                capture_output=True, text=True, check=False,
            )
        self.assertEqual(result.returncode, 1)
        self.assertIn("First failing check: save.windowSize", result.stdout)

    def test_replay_save_control_and_name_value(self) -> None:
        fixture = ROOT / "tests/fixtures/qc-calibration-20261202b"
        for old, new, failure in (
            ("AXButton [] [] 3121.0 487.0 85.0 41.0", "AXGroup [] [] 3121.0 487.0 85.0 41.0",
             "receipt.dialogDump.saveIdentity"),
            ("[lion-on-the-shore-2] 2153.0 428.0", "[Changed name] 2153.0 428.0",
             "receipt.nameFieldValueMatch"),
        ):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                copied = Path(directory) / "calibration"
                shutil.copytree(fixture, copied)
                dump = copied / "dialog-axdump.txt"
                data = dump.read_text()
                self.assertEqual(data.count(old), 1)
                title = "AXStaticText [] [Cortex Control]"
                self.assertEqual(data.count(title), 1)
                dump.write_text(data.replace(old, new).replace(title, "? [] []"))
                result = subprocess.run(
                    [str(self.helpers / "cortex-driver"), "--replay-calibration", str(copied)],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(result.returncode, 1)
                self.assertIn(f"First failing check: {failure}", result.stdout)

    def test_replay_browser_decoder_matches_live_reader(self) -> None:
        fixture = ROOT / "tests/fixtures/qc-calibration-20261202b"
        with tempfile.TemporaryDirectory() as directory:
            copied = Path(directory) / "calibration"
            shutil.copytree(fixture, copied)
            dump = copied / "browser-axdump.txt"
            data = dump.read_text()
            dump.write_text(data + " ? [] [] 0.0 0.0 0.0 0.0\n")
            command = [str(self.helpers / "cortex-driver"), "--replay-calibration", str(copied)]
            result = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 1)
            self.assertIn("First failing check: browser.completeControls", result.stdout)
            old = "AXRadioButton [GRID] [1] 2478.0 242.0 159.0 60.0"
            self.assertEqual(data.count(old), 1)
            dump.write_text(data.replace(old, "AXRadioButton [GRID] [1] 2478.0 242.0 0.0 60.0"))
            result = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("PASS browser.completeControls", result.stdout)

    def test_driver_offline_validation(self) -> None:
        driver = str(self.helpers / "cortex-driver")
        for flags, expected in [
            ([], 1), (["--slot", "8F"], 1),
            (["--slot", "7A", "--verify-via", "8G"], 1),
            (["--slot", "8F", "--verify-via", "7A"], 1),
            (["--slot", "4A", "--verify-via", "8G"], 1),
            (["--slot", "8F", "--verify-via", "4A"], 1),
            (["--slot", "7A", "--verify-via", "8G", "--allow-reference", "7B"], 1),
            (["--slot", "7A", "--verify-via", "8G", "--allow-reference", "7A"], 0),
            (["--slot", "8F", "--verify-via", "7A", "--allow-reference", "7A"], 0),
            (["--slot", "8F", "--verify-via", "8G"], 0),
            (["--slot", "8F", "--slot", "8H", "--verify-via", "8G"], 1),
            (["--slot", "8F", "--verify-via", "8F"], 1),
        ]:
            with self.subTest(flags=flags):
                run = subprocess.run([driver, "--validate", str(self.report),
                                      "--safety-protocol", "user-save-v1", *flags],
                                     capture_output=True, text=True)
                self.assertEqual(run.returncode, expected, run.stderr)
        # A nonexistent report prevents app access even if argument validation regresses.
        for flags in [[], ["--slot", "7A", "--verify-via", "8G"],
                      ["--slot", "8F", "--verify-via", "7A"]]:
            run = subprocess.run([driver, "--report", str(self.helpers / "missing.json"),
                                  "--safety-protocol", "user-save-v1", *flags],
                                 capture_output=True, text=True)
            self.assertEqual(run.returncode, 1)
            self.assertIn("Explicit distinct slots", run.stderr)

    def test_direct_report_obeys_shared_report_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Generation.json"
            path.write_text("invalid JSON")  # Cannot reach app or device in any case.
            lock = path.with_name(".Generation.json.qc.lock")
            descriptor = os.open(lock, os.O_CREAT | os.O_RDWR, 0o600)
            command = [
                str(self.helpers / "cortex-driver"), "--report", str(path),
                "--safety-protocol", "user-save-v1", "--slot", "7H", "--verify-via", "7G",
            ]
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                run = subprocess.run(command, capture_output=True, text=True)
                self.assertEqual(run.returncode, 1)
                self.assertIn("report", json.loads(run.stdout)["error"].lower())
                self.assertIn("lock", json.loads(run.stdout)["error"].lower())
                inherited = subprocess.run(
                    [*command, "--report-lock-fd", str(descriptor)], pass_fds=(descriptor,),
                    capture_output=True, text=True,
                )
                self.assertEqual(inherited.returncode, 1)
                self.assertNotIn("lock", json.loads(inherited.stdout)["error"].lower())
                competitor = os.open(lock, os.O_RDWR)
                try:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(competitor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                finally:
                    os.close(competitor)
                other = os.open(path, os.O_RDONLY)
                try:
                    mismatched = subprocess.run(
                        [*command, "--report-lock-fd", str(other)], pass_fds=(other,),
                        capture_output=True, text=True,
                    )
                    self.assertEqual(mismatched.returncode, 1)
                    self.assertIn("lock", json.loads(mismatched.stdout)["error"].lower())
                finally:
                    os.close(other)
            finally:
                os.close(descriptor)

    def test_driver_requires_exact_safety_protocol(self) -> None:
        command = [str(self.helpers / "cortex-driver"), "--validate", str(self.report),
                   "--slot", "8F", "--verify-via", "8G"]
        for flags, expected in [
            ([], 1),
            (["--safety-protocol", "unknown"], 1),
            (["--safety-protocol", "user-save-v1", "--safety-protocol", "user-save-v1"], 1),
            (["--safety-protocol", "vacancy-v1"], 1),
            (["--safety-protocol", "user-save-v1"], 0),
        ]:
            with self.subTest(flags=flags):
                run = subprocess.run(command + flags, capture_output=True, text=True)
                self.assertEqual(run.returncode, expected, run.stderr)

    def test_bank_and_midi_uid_options_offline(self) -> None:
        driver = str(self.helpers / "cortex-driver")
        recall = str(self.helpers / "qc-recall")
        for slot, via, flags, expected in [
            ("3A", "7G", [], 1),
            ("7H", "6H", [], 1),
            ("3A", "6H", ["--allow-bank", "3"], 1),
            ("3A", "6H", ["--allow-bank", "3", "--allow-bank", "6"], 0),
            ("4A", "7G", ["--allow-bank", "4"], 1),
            ("4A", "7G", ["--allow-reference", "7A"], 1),
            ("4A", "7G", ["--allow-bank", "4", "--allow-reference", "7A"], 0),
            ("7H", "7G", ["--midi-uid", "12345"], 0),
            ("7H", "7G", ["--midi-uid", "-12345"], 0),
            ("7H", "7G", ["--midi-uid", "0"], 1),
            ("7H", "7G", ["--midi-uid", "01"], 1),
            ("7H", "7G", ["--midi-uid", "2147483648"], 1),
            ("7H", "7G", ["--midi-uid", "1", "--midi-uid", "2"], 1),
            ("7H", "7G", ["--allow-bank", "7"], 1),
            ("7H", "7G", ["--allow-bank", "3", "--allow-bank", "3"], 1),
        ]:
            with self.subTest(slot=slot, via=via, flags=flags):
                run = subprocess.run(
                    [driver, "--validate", str(self.report), "--safety-protocol", "user-save-v1",
                     "--slot", slot, "--verify-via", via, *flags], capture_output=True, text=True,
                )
                self.assertEqual(run.returncode, expected, run.stderr)
        for slot, flags, expected in [
            ("3A", [], 2),
            ("3A", ["--allow-bank", "4"], 2),
            ("3A", ["--allow-bank", "3"], 0),
            ("4A", ["--allow-reference", "7A"], 2),
            ("4A", ["--allow-bank", "4", "--allow-reference", "7A"], 0),
            ("7H", ["--midi-uid", "12345"], 0),
            ("7H", ["--midi-uid", "-12345"], 0),
            ("7H", ["--midi-uid", "0"], 2),
            ("7H", ["--midi-uid", "01"], 2),
            ("7H", ["--midi-uid", "2147483648"], 2),
            ("7H", ["--midi-uid", "1", "--midi-uid", "2"], 2),
            ("7H", ["--allow-bank", "7"], 2),
            ("7H", ["--allow-bank", "3", "--allow-bank", "3"], 2),
        ]:
            with self.subTest(slot=slot, flags=flags):
                run = subprocess.run(
                    [recall, slot, "--bank-scheme", "standard-8", "--validate", *flags],
                    capture_output=True, text=True,
                )
                self.assertEqual(run.returncode, expected, run.stderr)

    def test_hardware_verified_requires_json_false(self) -> None:
        for value, expected in [(False, 0), (0, 1), (0.0, 1), (True, 1), (None, 1), ("false", 1)]:
            with self.subTest(value=value):
                path = self.helpers / "strict-bool.json"
                path.write_text(json.dumps({**report(), "hardware_verified": value}))
                command = [
                    str(self.helpers / "cortex-driver"), "--validate", str(path),
                    "--safety-protocol", "user-save-v1", "--slot", "8F", "--verify-via", "8G",
                ]
                run = subprocess.run(command, capture_output=True, text=True)
                self.assertEqual(run.returncode, expected, run.stderr)

    def test_recall_offline_slot_and_scene_validation(self) -> None:
        recall = str(self.helpers / "qc-recall")
        for flags, expected, output in [
            ([], 2, ""), (["7A"], 2, ""), (["7A", "--allow-reference", "7B"], 2, ""),
            (["7A", "--allow-reference", "7A"], 0, "msb=0 lsb=1 program=48 scene=-1"),
            (["8F"], 0, "msb=0 lsb=1 program=61 scene=-1"),
            (["17A", "--scene", "C"], 0, "msb=1 lsb=1 program=0 scene=2"),
            (["32H"], 0, "msb=1 lsb=1 program=127 scene=-1"),
            (["07A"], 2, ""), (["33A"], 2, ""), (["8F", "--scene", "I"], 2, ""),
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
            (["8F"], 2, ""),
            (["7A", "--bank-scheme", "hybrid-4"], 2, ""),
            (["4A", "--bank-scheme", "standard-8", "--allow-bank", "4"], 2, ""),
            (["4A", "--bank-scheme", "standard-8", "--allow-reference", "7A",
              "--allow-bank", "4"], 0, "program=24"),
            (["8F", "--bank-scheme", "standard-8"], 0, "program=61"),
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
                    [driver, "--validate", str(path), "--safety-protocol", "user-save-v1",
                     "--slot", "8F", "--verify-via", "8G"],
                    capture_output=True, text=True,
                )
                self.assertEqual(run.returncode, expected, run.stderr)

    def test_validate_refuses_report_with_saved_records(self) -> None:
        path = self.helpers / "prior.json"
        path.write_text(json.dumps({
            **report(), "native_qc": {"status": "partial", "presets": result("8F")["presets"]}
        }))
        run = subprocess.run(
            [str(self.helpers / "cortex-driver"), "--validate", str(path),
             "--safety-protocol", "user-save-v1", "--slot", "8F", "--verify-via", "8G"],
            capture_output=True, text=True,
        )
        self.assertEqual(run.returncode, 1)
        self.assertIn("reconciled", run.stderr)

    def test_preflight_rejects_malformed_uid_before_permissions(self) -> None:
        driver = str(self.helpers / "cortex-driver")
        for flags in [
            ["--midi-uid"], ["--midi", "12345"], ["--midi-uid", "0"],
            ["--midi-uid", "01"], ["--midi-uid", "2147483648"],
            ["--midi-uid", "1", "--midi-uid", "2"],
        ]:
            with self.subTest(flags=flags):
                run = subprocess.run(
                    [driver, "--preflight", *flags], capture_output=True, text=True
                )
                self.assertEqual(run.returncode, 1)
                self.assertRegex(run.stderr, "Invalid MIDI UID|Use --preflight")

    def test_synthetic_save_rows_and_bank_display(self) -> None:
        executable = self.helpers / "qc-safety-tests"
        subprocess.run(
            ["xcrun", "swiftc", "-parse-as-library", "-import-objc-header",
             str(ROOT / "quad_cortex/qc-midi.h"), str(ROOT / "quad_cortex/cortex-driver.swift"),
             str(ROOT / "quad_cortex/qc-safety.swift"), str(ROOT / "tests/qc_safety_tests.swift"),
             "-o", str(executable)],
            check=True, capture_output=True, text=True,
        )
        subprocess.run([str(executable)], check=True, capture_output=True, text=True)

    def test_live_panel_ax_decode_fails_closed(self) -> None:
        source = (ROOT / "quad_cortex/cortex-driver.swift").read_text()
        for function in ("AXUIElementCopyAttributeValue", "AXUIElementCopyMultipleAttributeValues"):
            self.assertIn(function + "(", source)
            replacement = ("fakeAXCopyAttributeValue" if function == "AXUIElementCopyAttributeValue"
                           else "fakeAXCopyMultipleAttributeValues")
            source = source.replace(function + "(", replacement + "(")
        for actual, fake in {
            "AXUIElementCopyElementAtPosition(": "fakeAXCopyElementAtPosition(",
            "AXUIElementGetPid(": "fakeAXGetPid(",
            "NSWorkspace.shared.frontmostApplication": "fakeFrontmost()",
            "CGWarpMouseCursorPosition(": "fakeWarp(",
            "event.post(tap: .cghidEventTap)": "fakePost(event)",
            "event.postToPid(": "fakePostToPid(event, ",
            "try await Task.sleep(for: .seconds(seconds))": "fakePause(seconds)",
            "Date()": "fakeDate()",
            "try recognizedLines(in: region, screenshot: await screenshot())": "fakeModelLines()",
        }.items():
            self.assertIn(actual, source)
            source = source.replace(actual, fake)
        driver = self.helpers / "fake-ax-driver.swift"
        driver.write_text(source)
        executable = self.helpers / "qc-ax-decode-tests"
        subprocess.run(
            ["xcrun", "swiftc", "-parse-as-library", "-import-objc-header",
             str(ROOT / "quad_cortex/qc-midi.h"), str(driver),
             str(ROOT / "quad_cortex/qc-safety.swift"),
             str(ROOT / "tests/qc_ax_decode_tests.swift"),
             "-o", str(executable)],
            check=True, capture_output=True, text=True,
        )
        result = subprocess.run(
            [str(executable), str(ROOT / "tests/fixtures/qc-save-stage-20261202")],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_fake_sender_captures_the_actual_midi_packet(self) -> None:
        executable = self.helpers / "qc-midi-tests"
        subprocess.run(
            ["xcrun", "clang", "-I", str(ROOT / "quad_cortex"),
             str(ROOT / "tests/qc_midi_tests.c"), "-framework", "CoreMIDI",
             "-framework", "CoreFoundation", "-o", str(executable)],
            check=True, capture_output=True, text=True,
        )
        subprocess.run([str(executable)], check=True, capture_output=True, text=True)
