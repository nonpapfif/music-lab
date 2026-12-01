import tempfile
import unittest
from pathlib import Path

from mantra_presets import build_mantra


class MantraPresetTests(unittest.TestCase):
    def test_reverb_size_zero_is_repaired_during_explicit_edits(self) -> None:
        prefix = b"mantra\0\x01\x02reverbSize\0\x01\x03\x05"
        active = b"reverbActive\0\x01\x06\x05true\0\0"
        inactive = b"reverbActive\0\x01\x07\x05false\0\0"
        for size, edits, expected in (
            (b"0", {"reverbActive": "false", "reverbSize": "3"}, prefix + b"1\0" + inactive),
            (b"2", {"reverbSize": "3"}, prefix + b"3\0" + active),
        ):
            with self.subTest(size=size), tempfile.TemporaryDirectory() as directory:
                source = Path(directory) / "source.xml"
                target = Path(directory) / "target.xml"
                original = prefix + size + b"\0" + active
                source.write_bytes(original)
                build_mantra(source, target, edits.copy())
                self.assertEqual(target.read_bytes(), expected)
                self.assertEqual(source.read_bytes(), original)
