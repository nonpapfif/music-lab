import os
import stat
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from neural_preset import load, write_preset

FIXTURE = (
    b"nolly-x\0\x01\x01name\0\x01\x07\x05Draft\0\x01\x02"
    b"amp\0\x00\x01\x01"
    b"parameter\0\x01\x01gain\0\x01\x06\x050.25\0\x00"
    b"metadata\0\x01\x01opaque\0\x01\x04\x00\xff\xa1\x40\x00"
)


class NeuralPresetTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.source = self.folder / "input.preset"
        self.target = self.folder / "output.preset"
        self.source.write_bytes(FIXTURE)
        self.preset = load(self.source, "nolly-x")

    def test_nested_preset_round_trips_and_changes_only_the_requested_field(self) -> None:
        write_preset(self.preset, self.target, {})
        self.assertEqual(self.target.read_bytes(), FIXTURE)

        write_preset(self.preset, self.target, {"gain": "0.75"})
        self.assertEqual(self.target.read_bytes(), FIXTURE.replace(b"0.25", b"0.75"))
        self.assertEqual(load(self.target, "nolly-x").field("gain")[1], "0.75")
        self.assertEqual(self.preset.field("gain")[1], "0.75")
        self.assertEqual(self.source.read_bytes(), FIXTURE)

    def test_rejects_source_aliases(self) -> None:
        link = self.folder / "link.preset"
        link.symlink_to(self.source.name)
        hard_link = self.folder / "hard-link.preset"
        hard_link.hardlink_to(self.source)
        aliases = [self.source, Path(os.path.relpath(self.source)), link, hard_link]
        case_alias = self.source.with_name("INPUT.PRESET")
        if case_alias.exists():
            aliases.append(case_alias)
        for target in aliases:
            with self.subTest(target=target):
                with self.assertRaisesRegex(ValueError, "same file"):
                    write_preset(self.preset, target, {"gain": "0.75"})
                self.assertEqual(self.source.read_bytes(), FIXTURE)
        self.assertEqual(set(self.folder.iterdir()), {self.source, link, hard_link})

    def test_interrupted_write_keeps_existing_target(self) -> None:
        self.target.write_bytes(b"existing target")
        real_open = Path.open

        @contextmanager
        def interrupted_open(path, mode="r", *args, **kwargs):
            with real_open(path, mode, *args, **kwargs) as stream:
                if mode in {"wb", "xb"}:
                    emit = stream.write

                    def interrupted_write(data: bytes) -> int:
                        emit(data[:4])
                        raise OSError("write interrupted")

                    with patch.object(stream, "write", interrupted_write):
                        yield stream
                else:
                    yield stream

        with patch.object(Path, "open", interrupted_open):
            with self.assertRaisesRegex(OSError, "write interrupted"):
                write_preset(self.preset, self.target, {"gain": "0.75"})
        self.assertEqual(self.target.read_bytes(), b"existing target")
        self.assertEqual(self.preset.field("gain")[1], "0.75")
        self.assertEqual(set(self.folder.iterdir()), {self.source, self.target})

    def test_readback_failure_keeps_existing_target(self) -> None:
        self.target.write_bytes(b"existing target")
        for data, error in (
            (b"nolly-x", "Truncated preset"),
            (FIXTURE, r"output\.preset did not retain gain"),
        ):
            with self.subTest(error=error), patch.object(self.preset, "encode", return_value=data):
                with self.assertRaisesRegex(ValueError, error):
                    write_preset(self.preset, self.target, {"gain": "0.75"})
                self.assertEqual(self.target.read_bytes(), b"existing target")
                self.assertEqual(self.preset.field("gain")[1], "0.75")
                self.assertEqual(set(self.folder.iterdir()), {self.source, self.target})

    def test_failed_readback_leaves_new_target_absent(self) -> None:
        with patch.object(Path, "read_bytes", side_effect=OSError("read interrupted")):
            with self.assertRaisesRegex(OSError, "read interrupted"):
                write_preset(self.preset, self.target, {"gain": "0.75"})
        self.assertEqual(set(self.folder.iterdir()), {self.source})

    def test_saved_file_is_the_file_read_back(self) -> None:
        real_read = Path.read_bytes
        checked = []

        def record_read(path: Path) -> bytes:
            self.assertEqual(path.parent, self.target.parent)
            self.assertFalse(self.target.exists())
            checked.append(path.stat())
            return real_read(path)

        with patch.object(Path, "read_bytes", record_read):
            write_preset(self.preset, self.target, {"gain": "0.75"})
        self.assertEqual(len(checked), 1)
        self.assertTrue(os.path.samestat(checked[0], self.target.stat()))
        self.assertEqual(set(self.folder.iterdir()), {self.source, self.target})

    def test_failed_replace_preserves_target_and_unrelated_files(self) -> None:
        self.target.write_bytes(b"existing target")
        unrelated = self.folder / ".preset-unrelated.tmp"
        unrelated.write_bytes(b"another save")
        with patch.object(Path, "replace", side_effect=OSError("replace interrupted")):
            with self.assertRaisesRegex(OSError, "replace interrupted"):
                write_preset(self.preset, self.target, {"gain": "0.75"})
        self.assertEqual(self.target.read_bytes(), b"existing target")
        self.assertEqual(unrelated.read_bytes(), b"another save")
        self.assertEqual(set(self.folder.iterdir()), {self.source, self.target, unrelated})

    def test_invalid_second_edit_keeps_target_and_first_edit(self) -> None:
        self.target.write_bytes(b"existing target")
        with self.assertRaisesRegex(ValueError, "Expected one string field named absent"):
            write_preset(self.preset, self.target, {"gain": "0.75", "absent": "1"})
        self.assertEqual(self.preset.field("gain")[1], "0.75")
        self.assertEqual(self.target.read_bytes(), b"existing target")
        self.assertEqual(set(self.folder.iterdir()), {self.source, self.target})

    def test_symlink_target_keeps_link_and_uses_referent_permissions(self) -> None:
        output_folder = self.folder / "outputs"
        output_folder.mkdir()
        output = output_folder / "preset"
        self.target.symlink_to(output)
        old_mask = os.umask(0o027)
        try:
            control = self.folder / "control"
            control.write_bytes(b"normal new file")
            write_preset(self.preset, self.target, {})
            self.assertEqual(
                stat.S_IMODE(output.stat().st_mode), stat.S_IMODE(control.stat().st_mode)
            )
            output.chmod(0o604)
            write_preset(self.preset, self.target, {"gain": "0.75"})
        finally:
            os.umask(old_mask)
        self.assertTrue(self.target.is_symlink())
        self.assertEqual(output.read_bytes(), FIXTURE.replace(b"0.25", b"0.75"))
        self.assertEqual(stat.S_IMODE(output.stat().st_mode), 0o604)
        self.assertEqual(set(output_folder.iterdir()), {output})
        self.assertEqual(
            set(self.folder.iterdir()), {self.source, self.target, output_folder, control}
        )
