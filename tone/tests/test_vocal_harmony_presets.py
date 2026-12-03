"""Check experimental multivoice harmony field mapping and preset readback."""

import tempfile
import unittest
from pathlib import Path
from typing import Any

from mantra_presets import build_mantra
from research.vocal_harmony_presets import DEFAULT, harmony_voice_fields, readback


class VocalHarmonyPresetTests(unittest.TestCase):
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
