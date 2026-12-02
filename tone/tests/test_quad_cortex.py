import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from quad_cortex.qc_catalog import describe_chain, load_catalog
from quad_cortex.qc_control import apply_native_qc, read_qc_driver_result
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
                with patch("quad_cortex.qc_control.subprocess.run", return_value=response) as run:
                    apply_native_qc(path.parent, Path("fake-driver"), slots=[slot],
                                    verify_via="2G", allow_reference=allow)
                command = ["fake-driver", "--report", str(path.resolve()),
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
            (["--slot", "7A", "--verify-via", "2G", "--allow-reference", "7B"], 1),
            (["--slot", "7A", "--verify-via", "2G", "--allow-reference", "7A"], 0),
            (["--slot", "2F", "--verify-via", "7A", "--allow-reference", "7A"], 0),
            (["--slot", "2F", "--verify-via", "2G"], 0),
            (["--slot", "2F", "--slot", "2H", "--verify-via", "2G"], 1),
            (["--slot", "2F", "--verify-via", "2F"], 1),
        ]:
            with self.subTest(flags=flags):
                run = subprocess.run([driver, "--validate", str(self.report), *flags],
                                     capture_output=True, text=True)
                self.assertEqual(run.returncode, expected, run.stderr)
        # A nonexistent report prevents app access even if argument validation regresses.
        for flags in [[], ["--slot", "7A", "--verify-via", "2G"],
                      ["--slot", "2F", "--verify-via", "7A"]]:
            run = subprocess.run([driver, "--report", str(self.helpers / "missing.json"), *flags],
                                 capture_output=True, text=True)
            self.assertEqual(run.returncode, 1)
            self.assertIn("Explicit distinct slots", run.stderr)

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
                run = subprocess.run([recall, *flags, "--validate"],
                                     capture_output=True, text=True)
                self.assertEqual(run.returncode, expected, run.stderr)
                self.assertIn(output, run.stdout)
