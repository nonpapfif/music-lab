import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mantra_presets import build_mantra

PREFIX = b"mantra\0\x01\x02reverbSize\0\x01\x03\x05"
ACTIVE = b"reverbActive\0\x01\x06\x05true\0\0"
INACTIVE = b"reverbActive\0\x01\x07\x05false\0\0"


class MantraPresetTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.source = self.folder / "source.xml"
        self.target = self.folder / "target.xml"
        self.source.write_bytes(PREFIX + b"0\0" + ACTIVE)

    def test_reverb_size_zero_honors_explicit_edits(self) -> None:
        for size, edits, expected in (
            (b"0", {"reverbActive": "false", "reverbSize": "3"}, PREFIX + b"3\0" + INACTIVE),
            (b"0", {"reverbSize": "0"}, PREFIX + b"0\0" + ACTIVE),
            (b"0", {"reverbActive": "false"}, PREFIX + b"1\0" + INACTIVE),
            (b"2", {"reverbSize": "3"}, PREFIX + b"3\0" + ACTIVE),
        ):
            with self.subTest(size=size):
                original = PREFIX + size + b"\0" + ACTIVE
                self.source.write_bytes(original)
                build_mantra(self.source, self.target, edits.copy())
                self.assertEqual(self.target.read_bytes(), expected)
                self.assertEqual(self.source.read_bytes(), original)

    def test_refuses_target_symlink_to_source(self) -> None:
        self.target.symlink_to(self.source.name)
        with self.assertRaisesRegex(ValueError, "same file"):
            build_mantra(self.source, self.target, {"reverbActive": "false"})
        self.assertTrue(self.target.is_symlink())
        self.assertEqual(self.source.read_bytes(), PREFIX + b"0\0" + ACTIVE)
        self.assertEqual(set(self.folder.iterdir()), {self.source, self.target})

    def test_failed_readback_keeps_existing_target(self) -> None:
        self.target.write_bytes(b"previous preset")
        real_read = Path.read_bytes

        def corrupt_readback(path: Path) -> bytes:
            return real_read(path) if path == self.source else b"mantra"

        with patch.object(Path, "read_bytes", corrupt_readback):
            with self.assertRaisesRegex(ValueError, "Truncated preset"):
                build_mantra(self.source, self.target, {"reverbActive": "false"})
        self.assertEqual(self.source.read_bytes(), PREFIX + b"0\0" + ACTIVE)
        self.assertEqual(self.target.read_bytes(), b"previous preset")
        self.assertEqual(set(self.folder.iterdir()), {self.source, self.target})

    def test_invalid_second_edit_keeps_existing_target(self) -> None:
        self.target.write_bytes(b"previous preset")
        with self.assertRaisesRegex(ValueError, "Expected one string field named absent"):
            build_mantra(self.source, self.target, {"reverbActive": "false", "absent": "1"})
        self.assertEqual(self.source.read_bytes(), PREFIX + b"0\0" + ACTIVE)
        self.assertEqual(self.target.read_bytes(), b"previous preset")
        self.assertEqual(set(self.folder.iterdir()), {self.source, self.target})
