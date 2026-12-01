import errno
import os
import pickle
import stat
import tempfile
import unittest
from collections.abc import Iterator
from contextlib import chdir, contextmanager
from copy import copy, deepcopy
from pathlib import Path
from typing import IO, Any
from unittest.mock import patch

from neural_preset import load, write_preset

FIXTURE = (
    b"nolly-x\0\x01\x01name\0\x01\x07\x05Draft\0\x01\x02"
    b"amp\0\x00\x01\x01"
    b"parameter\0\x01\x01gain\0\x01\x06\x050.25\0\x00"
    b"metadata\0\x01\x01opaque\0\x01\x04\x00\xff\xa1\x40\x00"
)
REPLACEMENT = FIXTURE.replace(b"0.25", b"0.75")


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

    def test_rejects_replaced_source_and_its_aliases(self) -> None:
        self.target.write_bytes(REPLACEMENT)
        old_source = self.folder / "original.preset"
        old_source.hardlink_to(self.source)
        write_preset(load(self.target, "nolly-x"), self.source, {})
        self.assertFalse(self.source.samefile(old_source))
        link = self.folder / "link.preset"
        link.symlink_to(self.source.name)
        hard_link = self.folder / "hard-link.preset"
        hard_link.hardlink_to(self.source)
        aliases = [self.source, link, hard_link]
        case_alias = self.source.with_name("INPUT.PRESET")
        if case_alias.exists():
            aliases.append(case_alias)
        for target in aliases:
            with self.subTest(target=target):
                with self.assertRaisesRegex(ValueError, "same file"):
                    write_preset(self.preset, target, {})
                self.assertEqual(target.read_bytes(), REPLACEMENT)
        self.assertEqual(old_source.read_bytes(), FIXTURE)
        self.assertEqual(self.target.read_bytes(), REPLACEMENT)
        self.assertEqual(
            set(self.folder.iterdir()), {self.source, self.target, old_source, link, hard_link}
        )

    def test_relative_source_stays_protected_after_chdir(self) -> None:
        with chdir(self.folder):
            preset = load(Path(self.source.name), "nolly-x")
        self.source.rename(self.target)
        self.source.write_bytes(REPLACEMENT)
        other_folder = self.folder / "other"
        other_folder.mkdir()
        with chdir(other_folder):
            with self.assertRaisesRegex(ValueError, "same file"):
                write_preset(preset, self.source, {})
        self.assertEqual(self.source.read_bytes(), REPLACEMENT)
        self.assertEqual(self.target.read_bytes(), FIXTURE)
        self.assertEqual(set(self.folder.iterdir()), {self.source, self.target, other_folder})
        self.assertEqual(list(other_folder.iterdir()), [])

    def test_retargeted_source_symlink_protects_both_files(self) -> None:
        link = self.folder / "source-link.preset"
        link.symlink_to(self.source.name)
        preset = load(link, "nolly-x")
        self.target.write_bytes(REPLACEMENT)
        link.unlink()
        link.symlink_to(self.target.name)
        for target in (self.source, self.target, link):
            with self.subTest(target=target):
                with self.assertRaisesRegex(ValueError, "same file"):
                    write_preset(preset, target, {})
        self.assertEqual(os.readlink(link), self.target.name)
        self.assertEqual(self.source.read_bytes(), FIXTURE)
        self.assertEqual(self.target.read_bytes(), REPLACEMENT)
        self.assertEqual(set(self.folder.iterdir()), {self.source, self.target, link})

    def test_renamed_source_remains_protected(self) -> None:
        self.source.rename(self.target)
        with self.assertRaisesRegex(ValueError, "same file"):
            write_preset(self.preset, self.target, {"gain": "0.75"})
        self.assertEqual(self.target.read_bytes(), FIXTURE)
        self.assertEqual(set(self.folder.iterdir()), {self.target})

    def test_saves_to_deleted_source_path(self) -> None:
        self.source.unlink()
        write_preset(self.preset, self.source, {"gain": "0.75"})
        self.assertEqual(self.source.read_bytes(), REPLACEMENT)
        self.assertEqual(set(self.folder.iterdir()), {self.source})

    def test_copy_and_pickle_preserve_both_source_checks(self) -> None:
        equal_source = self.folder / "equal.preset"
        equal_source.write_bytes(FIXTURE)
        equal_node = load(equal_source, "nolly-x")
        self.source.rename(self.target)
        self.source.write_bytes(REPLACEMENT)
        for name, preset in (
            ("copy", copy(self.preset)),
            ("deepcopy", deepcopy(self.preset)),
            ("pickle", pickle.loads(pickle.dumps(self.preset))),
        ):
            self.assertEqual(preset, equal_node)
            self.assertEqual(repr(preset), repr(equal_node))
            for target in (self.target, self.source):
                with self.subTest(method=name, target=target):
                    with self.assertRaisesRegex(ValueError, "same file"):
                        write_preset(preset, target, {})
        self.assertEqual(self.source.read_bytes(), REPLACEMENT)
        self.assertEqual(self.target.read_bytes(), FIXTURE)
        self.assertEqual(set(self.folder.iterdir()), {self.source, self.target, equal_source})

    def test_propagates_source_stat_error_before_writing(self) -> None:
        real_stat = Path.stat
        source_error = PermissionError(errno.EACCES, "source stat denied")

        def denied_source_stat(path: Path, *, follow_symlinks: bool = True) -> os.stat_result:
            if path == self.source:
                raise source_error
            return real_stat(path, follow_symlinks=follow_symlinks)

        with patch.object(Path, "stat", denied_source_stat):
            with self.assertRaises(PermissionError) as raised:
                write_preset(self.preset, self.target, {"gain": "0.75"})
        self.assertIs(raised.exception, source_error)
        self.assertEqual(self.source.read_bytes(), FIXTURE)
        self.assertEqual(set(self.folder.iterdir()), {self.source})

    def test_interrupted_write_keeps_existing_target(self) -> None:
        self.target.write_bytes(b"existing target")
        real_open = Path.open

        @contextmanager
        def interrupted_open(
            path: Path, mode: str = "r", *args: Any, **kwargs: Any
        ) -> Iterator[IO[str] | IO[bytes]]:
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
        old_mask = os.umask(0o027)
        try:
            control = self.folder / "control"
            control.write_bytes(b"normal new file")
            write_preset(self.preset, output, {})
            self.assertEqual(
                stat.S_IMODE(output.stat().st_mode), stat.S_IMODE(control.stat().st_mode)
            )
            output.chmod(0o604)
            self.target.symlink_to(output)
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

    def test_unusable_symlink_referents_are_rejected(self) -> None:
        unrelated = self.folder / "existing.preset"
        unrelated.write_bytes(b"unrelated file")
        for index, (referent, error, code) in enumerate(
            (
                ("missing/../existing.preset", FileNotFoundError, errno.ENOENT),
                ("existing.preset/", NotADirectoryError, errno.ENOTDIR),
                ("absent.preset", FileNotFoundError, errno.ENOENT),
                ("link-3.preset", OSError, errno.ELOOP),
            )
        ):
            link = self.folder / f"link-{index}.preset"
            entries = set(self.folder.iterdir()) | {link}
            os.symlink(referent, link)
            with self.subTest(referent=referent):
                with self.assertRaises(error) as raised:
                    write_preset(self.preset, link, {"gain": "0.75"})
                self.assertEqual(raised.exception.errno, code)
                if code == errno.ENOENT:
                    self.assertIn("symlink", str(raised.exception))
                self.assertEqual(os.readlink(link), referent)
                self.assertEqual(unrelated.read_bytes(), b"unrelated file")
                self.assertEqual(self.source.read_bytes(), FIXTURE)
                self.assertEqual(set(self.folder.iterdir()), entries)

    def test_changed_symlink_referent_is_rejected(self) -> None:
        referent = self.folder / "referent.preset"
        other = self.folder / "other.preset"
        referent.write_bytes(b"original referent")
        other.write_bytes(b"other file")
        self.target.symlink_to(referent.name)
        with patch.object(Path, "resolve", autospec=True, return_value=other) as resolve:
            with self.assertRaisesRegex(ValueError, "symlink changed"):
                write_preset(self.preset, self.target, {"gain": "0.75"})
        resolve.assert_called_once_with(self.target, strict=True)
        self.assertEqual(referent.read_bytes(), b"original referent")
        self.assertEqual(other.read_bytes(), b"other file")
        self.assertEqual(os.readlink(self.target), referent.name)
        self.assertEqual(set(self.folder.iterdir()), {self.source, self.target, referent, other})

    def test_symlink_chain_in_linked_parent_keeps_all_links(self) -> None:
        real_parent = self.folder / "real"
        real_parent.mkdir()
        linked_parent = self.folder / "linked"
        linked_parent.symlink_to(real_parent.name, target_is_directory=True)
        destination = linked_parent / "destination.preset"
        write_preset(self.preset, destination, {})
        inner_link = real_parent / "inner.preset"
        inner_link.symlink_to(destination.name)
        self.target.symlink_to(linked_parent.name + "/" + inner_link.name)
        write_preset(self.preset, self.target, {"gain": "0.75"})
        self.assertEqual(destination.read_bytes(), FIXTURE.replace(b"0.25", b"0.75"))
        self.assertEqual(self.source.read_bytes(), FIXTURE)
        self.assertEqual(os.readlink(linked_parent), real_parent.name)
        self.assertEqual(os.readlink(inner_link), destination.name)
        self.assertEqual(os.readlink(self.target), "linked/inner.preset")
        self.assertEqual(set(real_parent.iterdir()), {inner_link, real_parent / destination.name})
        self.assertEqual(
            set(self.folder.iterdir()), {self.source, self.target, real_parent, linked_parent}
        )
