import tempfile
import unittest
from pathlib import Path

from neural_preset import load, write_preset


class NeuralPresetTests(unittest.TestCase):
    def test_nested_preset_round_trips_and_changes_only_the_requested_field(self) -> None:
        fixture = (
            b"nolly-x\0\x01\x01name\0\x01\x07\x05Draft\0\x01\x02"
            b"amp\0\x00\x01\x01"
            b"parameter\0\x01\x01gain\0\x01\x06\x050.25\0\x00"
            b"metadata\0\x01\x01opaque\0\x01\x04\x00\xff\xa1\x40\x00"
        )
        with tempfile.TemporaryDirectory() as folder:
            original = Path(folder) / "input.preset"
            target = Path(folder) / "output.preset"
            original.write_bytes(fixture)
            preset = load(original, "nolly-x")

            write_preset(preset, target, {})
            self.assertEqual(target.read_bytes(), fixture)

            write_preset(preset, target, {"gain": "0.75"})
            self.assertEqual(target.read_bytes(), fixture.replace(b"0.25", b"0.75"))
            self.assertEqual(load(target, "nolly-x").field("gain")[1], "0.75")
            self.assertEqual(original.read_bytes(), fixture)
