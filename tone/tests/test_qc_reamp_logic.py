"""Synthetic checks for the Logic receipt and live PCM reader."""

from __future__ import annotations

import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from research import qc_reamp_logic as logic
from research import qc_reamp_run_pcom as pcom
from research.qc_reamp_logic import check_layout, peek_pcm24, recording
from research.qc_reamp_logic_dataset import same_parameters
from research.qc_reamp_run_stock import points


class QcReampLogicTest(unittest.TestCase):
    def fixture(self) -> dict[str, Any]:
        return {
            "documentPath": str(Path("Sweep.logicx").resolve()),
            "window": {"title": "Sweep - Tracks", "width": 1024, "height": 893},
            "truncation": {"truncated": False},
            "treeText": (
                "18 toggle button Play, Value: 1\n"
                "20 toggle button Record, Value: 1\n"
                "307 switch record, Value: on\n"
                "319 button No Output\n323 button Input 3-4\n"
                "group Track 29 “QC Wet 3-4”, no output\n"
                "checkbox Record Enable, Value: 0\n"
                "group (selected) Track 31 “QC Wet 3-4”, no output\n"
                "checkbox Record Enable, recording, Value: 1\n"
                "group (selected) Track 31 “QC Wet 3-4”, no output\n"
                "checkbox Record Enable, recording, Value: 1\n"
            ),
        }

    def test_multiple_representations_of_same_track(self) -> None:
        state = self.fixture()
        self.assertTrue(recording(check_layout(state, Path("Sweep.logicx")), True))
        state["treeText"] += "group Track 32 “Other”\ncheckbox Record Enable, Value: 1\n"
        with self.assertRaisesRegex(RuntimeError, "Unexpected Logic"):
            check_layout(state, Path("Sweep.logicx"))

    def test_truncation_is_not_a_valid_readback(self) -> None:
        state = self.fixture()
        state["truncation"]["truncated"] = True
        with self.assertRaisesRegex(RuntimeError, "Unexpected Logic"):
            check_layout(state, Path("Sweep.logicx"))

    def test_same_title_other_document_is_rejected(self) -> None:
        state = self.fixture()
        with self.assertRaisesRegex(RuntimeError, "document path"):
            check_layout(state, Path("other/Sweep.logicx"))

    def test_unknown_record_click_outcome_checks_and_stops(self) -> None:
        active = self.fixture()
        stopped = self.fixture()
        stopped["treeText"] = stopped["treeText"].replace(
            "Value: 1", "Value: 0", 2
        ) + "bar, Value: 1,\nbeat, Value: 1,\n"
        error = subprocess.TimeoutExpired("Record delivered; reply lost", 15)
        with (tempfile.TemporaryDirectory() as temp,
              patch.object(logic, "sha256", return_value="test"),
              patch.object(subprocess, "run"),
              patch.object(logic, "snapshot", side_effect=[stopped, active, stopped]),
              patch.object(logic, "click", side_effect=[error, None]) as click):
            with self.assertRaises(subprocess.TimeoutExpired):
                logic.record(Path("Sweep.logicx"), Path(temp) / "take", "test", 100)
            self.assertEqual([c.args[0] for c in click.call_args_list],
                             [logic.RECORD_POINT, logic.STOP_POINT])

    def test_pcom_mismatched_family_rejected_before_hardware(self) -> None:
        with (tempfile.TemporaryDirectory() as temp,
              patch.object(pcom, "grid_call", side_effect=AssertionError("Reached QC")) as grid,
              patch.object(pcom, "load_plugin") as plugin):
            resume = Path(temp) / "resume-20261205"
            resume.mkdir()
            (resume / "logic-sweep-stimulus.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                pcom.run(Path(temp), "tim-cherubs-i", "Tim Henson Crunch Ch2", set(), False)
            grid.assert_not_called()
            plugin.assert_not_called()

    def test_pcom_requires_live_editor_and_au_channel_agreement(self) -> None:
        for editor, catalog, channel in (
            ("Tim Henson Crunch Ch1", "Crunch Amp Ch2", "Channel II"),
            ("Tim Henson Crunch Ch2", "Crunch Amp Ch1", "Channel II"),
            ("Tim Henson Crunch Ch2", "Crunch Amp Ch2", "Channel I"),
        ):
            with self.subTest(editor=editor, catalog=catalog, channel=channel):
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    pcom.validate_identity("tim-cherubs-ii", editor, catalog,
                                           {"amp_type": "Cherubs",
                                            "cherubs_amp_channel": channel})
        pcom.validate_identity("tim-cherubs-ii", "Tim Henson Crunch Ch2", "Crunch Amp Ch2",
                               {"amp_type": "Cherubs", "cherubs_amp_channel": "Channel II"})

    def test_unknown_record_click_does_not_stop_a_different_document(self) -> None:
        active = self.fixture()
        active["documentPath"] = str(Path("other/Sweep.logicx").resolve())
        stopped = self.fixture()
        stopped["treeText"] = stopped["treeText"].replace(
            "Value: 1", "Value: 0", 2
        ) + "bar, Value: 1,\nbeat, Value: 1,\n"
        error = subprocess.TimeoutExpired("Record delivered; reply lost", 15)
        with (tempfile.TemporaryDirectory() as temp,
              patch.object(logic, "sha256", return_value="test"),
              patch.object(subprocess, "run"),
              patch.object(logic, "snapshot", side_effect=[stopped, active]),
              patch.object(logic, "click", side_effect=error) as click):
            with self.assertRaisesRegex(RuntimeError, "document path"):
                logic.record(Path("Sweep.logicx"), Path(temp) / "take", "test", 100)
            self.assertEqual([c.args[0] for c in click.call_args_list], [logic.RECORD_POINT])

    def test_rf64_partial_frame_and_pcm_validation(self) -> None:
        fmt = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 2, 48000, 288000, 6, 24)
        sample = (2**22).to_bytes(3, "little")
        payload = sample + sample + b"\x01"
        raw = b"RF64" + b"\xff"*4 + b"WAVE" + fmt + b"data" + b"\xff"*4 + payload
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "wet.wav"
            path.write_bytes(raw)
            self.assertEqual(peek_pcm24(path), (1, 0.5))
            path.write_bytes(raw.replace(struct.pack("<I", 48000),
                                         struct.pack("<I", 44100), 1))
            with self.assertRaisesRegex(RuntimeError, "PCM format"):
                peek_pcm24(path)

    def test_ui_float_noise_is_not_a_knob_change(self) -> None:
        self.assertTrue(same_parameters({"output": "-0.0000014", "bright": "Off"},
                                        {"output": "0.0000000", "bright": "Off"}))
        self.assertFalse(same_parameters({"gain": "5.0"}, {"gain": "5.1"}))
        self.assertFalse(same_parameters({"bright": "Off"}, {"bright": "On"}))

    def test_stock_grid_uses_the_named_channel_volume(self) -> None:
        params = {key: "5" for key in ("volumenormal", "volumebright", "bass", "treble", "output")}
        for model, axis in (("US Tweed Basslad Normal", "volumenormal"),
                            ("Brit Plexi 100 Bright", "volumebright")):
            grid = points(model, params)
            self.assertEqual(len(grid), 5)
            self.assertEqual(grid[0][1][0], f"{axis}=2.0")
        with self.assertRaisesRegex(ValueError, "Drive or output control unavailable"):
            points("Unknown amp", params)
        ods = dict(volume="4", odcontent="6", channel="OD", bass="5", treble="5", output="0")
        self.assertEqual(points("Dumbbell ODS", ods)[0][1][0], "odcontent=2.0")
