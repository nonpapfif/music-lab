"""Read and edit the binary trees stored in local Neural DSP preset files."""

from __future__ import annotations

import errno
import os
import stat
from collections.abc import Iterator
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from uuid import uuid4


def take(stream: BytesIO, count: int) -> bytes:
    data = stream.read(count)
    if len(data) != count:
        raise ValueError("Truncated preset")
    return data


def count_from(stream: BytesIO) -> int:
    width = take(stream, 1)[0]
    if width > 4:
        raise ValueError("Invalid preset count")
    return int.from_bytes(take(stream, width), "little")


def count_bytes(value: int) -> bytes:
    width = (value.bit_length() + 7) // 8
    return bytes([width]) + value.to_bytes(width, "little")


def read_string(stream: BytesIO) -> str:
    value = bytearray()
    while (char := take(stream, 1)) != b"\0":
        value.extend(char)
    return value.decode()


@dataclass
class Node:
    tag: str
    attrs: dict[str, bytes]
    children: list[Node]
    _source: os.stat_result | None = field(default=None, init=False, repr=False, compare=False)
    _source_path: Path | None = field(default=None, init=False, repr=False, compare=False)

    @classmethod
    def read(cls, stream: BytesIO) -> Node:
        tag = read_string(stream)
        attrs = {}
        for _ in range(count_from(stream)):
            key = read_string(stream)
            attrs[key] = take(stream, count_from(stream))
        return cls(tag, attrs, [cls.read(stream) for _ in range(count_from(stream))])

    def encode(self) -> bytes:
        parts = [self.tag.encode(), b"\0", count_bytes(len(self.attrs))]
        for key, value in self.attrs.items():
            parts.extend([key.encode(), b"\0", count_bytes(len(value)), value])
        parts.append(count_bytes(len(self.children)))
        parts.extend(child.encode() for child in self.children)
        return b"".join(parts)

    def walk(self) -> Iterator[Node]:
        yield self
        for child in self.children:
            yield from child.walk()

    def field(self, key: str) -> tuple[Node, str]:
        name = key
        nodes = [node for node in self.walk() if key in node.attrs]
        if not nodes and "." in key:
            tag, name = key.rsplit(".", 1)
            nodes = [node for node in self.walk() if node.tag == tag and name in node.attrs]
        if len(nodes) != 1:
            raise ValueError(f"Expected one string field named {key}")
        raw = nodes[0].attrs[name]
        if raw[:1] != b"\x05" or raw[-1:] != b"\0":
            raise ValueError(f"Unexpected value type for {key}")
        return nodes[0], raw[1:-1].decode()

    def set(self, key: str, value: str) -> None:
        node, _ = self.field(key)
        name = key if key in node.attrs else key.rpartition(".")[2]
        node.attrs[name] = b"\x05" + value.encode() + b"\0"


def _decode(raw: bytes, tag: str, path: Path) -> Node:
    stream = BytesIO(raw)
    node = Node.read(stream)
    if node.tag != tag or stream.read() or node.encode() != raw:
        raise ValueError(f"Unsupported preset structure: {path}")
    return node


def load(path: Path, tag: str) -> Node:
    source_path = path.absolute()
    with source_path.open("rb") as stream:
        node = _decode(stream.read(), tag, path)
        node._source = os.fstat(stream.fileno())
        node._source_path = source_path
    return node


def write_preset(preset: Node, target: Path, edits: dict[str, str]) -> None:
    """Verify a temporary preset before replacing the destination or its symlink referent."""
    for key, value in edits.items():
        preset.set(key, value)

    try:
        existing = target.stat()
    except FileNotFoundError:
        existing = None

    destination = target
    if target.is_symlink():
        if existing is None:
            raise FileNotFoundError(errno.ENOENT, "Preset target symlink has no referent", target)
        destination = target.resolve(strict=True)
        if not os.path.samestat(existing, destination.stat()):
            raise ValueError(f"Preset target symlink changed during resolution: {target}")

    current_source = None
    if preset._source_path is not None:
        try:
            current_source = preset._source_path.stat()
        except FileNotFoundError:
            pass

    if existing is not None:
        if any(
            source is not None and os.path.samestat(source, existing)
            for source in (preset._source, current_source)
        ):
            raise ValueError(f"Preset target is the same file as the source: {target}")
        # Honor the existing file's access permissions without truncating it.
        with destination.open("r+b"):
            pass

    temporary = destination.with_name(f".preset-{uuid4().hex}.tmp")
    stream = temporary.open("xb")
    try:
        with stream as output:
            output.write(preset.encode())
            output.flush()
        if existing is not None:
            temporary.chmod(stat.S_IMODE(existing.st_mode))
        restored = _decode(temporary.read_bytes(), preset.tag, target)
        for key, value in edits.items():
            if restored.field(key)[1] != value:
                raise ValueError(f"{target.name} did not retain {key}")
        temporary.replace(destination)
    except BaseException as error:
        try:
            temporary.unlink(missing_ok=True)
        except OSError as cleanup_error:
            error.add_note(f"Could not remove temporary preset: {cleanup_error}")
        raise
