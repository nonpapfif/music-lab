"""Check experimental multivoice harmony field mapping and preset readback."""

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from mantra_presets import build_mantra
from research import vocal_harmony_presets
from research.render_vocal_fx import hash_file
from research.vocal_harmony_presets import DEFAULT, harmony_voice_fields, readback


class VocalHarmonyPresetTests(unittest.TestCase):
    def test_frozen_truth_path_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calibration = root / "model.json"
            calibration.write_text("{}")
            truth = root / "truth.json"
            truth.write_text(json.dumps({"id": "example", "split": "test"}))
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps([str(truth)]))
            frozen = root / "frozen.json"
            with patch.object(vocal_harmony_presets, "CALIBRATION_SHA", hash_file(calibration)):
                with self.assertRaisesRegex(ValueError, "requires frozen"):
                    vocal_harmony_presets.evaluate(
                        manifest,
                        root / "pred.jsonl",
                        calibration,
                        root / "out",
                        "test",
                        frozen,
                        0.35,
                    )
                frozen.write_text(
                    json.dumps(
                        {
                            "items": [{"id": "example", "split": "test", "files": {}}],
                            "mantra_fit": 0.35,
                        }
                    )
                )
                with self.assertRaisesRegex(ValueError, "Truth record not in freeze"):
                    vocal_harmony_presets.evaluate(
                        manifest,
                        root / "pred.jsonl",
                        calibration,
                        root / "out",
                        "test",
                        frozen,
                        0.35,
                    )

    def test_octave_and_key(self) -> None:
        candidate: dict[str, Any] = {
            "mode": "diatonic",
            "key": {"root": 4, "mode": "minor"},
            "voices": [{"shift": 9}, {"shift": -9}, {"shift": 2}, {"shift": -2}],
        }
        fields = harmony_voice_fields(candidate)
        self.assertEqual(fields["parameters.key"], "7")
        self.assertEqual(fields["parameters.scale"], "2")
        self.assertEqual(fields["voicePair1.voice1Octave"], "2")
        self.assertEqual(fields["voicePair1.voice1Interval"], "2")
        self.assertEqual(fields["voicePair2.voice1Octave"], "0")
        self.assertEqual(fields["voicePair2.voice1Interval"], "-2")
        candidate["voices"].append({"shift": 4})
        with self.assertRaises(ValueError):
            harmony_voice_fields(candidate)

    @unittest.skipUnless(DEFAULT.is_file(), "Installed Mantra default is required")
    def test_real_readback(self) -> None:
        candidate = {
            "mode": "diatonic",
            "key": {"root": 4, "mode": "minor"},
            "voices": [{"shift": 9}, {"shift": -9}, {"shift": 2}],
        }
        with tempfile.TemporaryDirectory() as work:
            dst = Path(work) / "candidate.xml"
            build_mantra(DEFAULT, dst, harmony_voice_fields(candidate))
            self.assertEqual(readback(dst), {"scale": 2, "key": 4, "shifts": [-9, 2, 9]})
            empty = {**candidate, "voices": []}
            dst = Path(work) / "inactive.xml"
            build_mantra(DEFAULT, dst, harmony_voice_fields(empty))
            self.assertEqual(readback(dst)["shifts"], [])
