"""Rasterize score pages in a subprocess scoped to one export."""

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from pickle import HIGHEST_PROTOCOL, dump, load
from subprocess import PIPE, Popen
from typing import IO


def rasterize_page(svg: str) -> bytes:
    from resvg_py import svg_to_bytes

    return svg_to_bytes(svg_string=svg, width=2480, background="#ffffff")


def send(stream: IO[bytes], value: str | bytes | Exception) -> None:
    # Both ends of the private pipe belong to this module.
    dump(value, stream, protocol=HIGHEST_PROTOCOL)
    stream.flush()


@contextmanager
def page_worker() -> Iterator[tuple[IO[bytes], IO[bytes]]]:
    with Popen([sys.executable, str(Path(__file__).resolve())], stdin=PIPE, stdout=PIPE) as child:
        assert child.stdin is not None and child.stdout is not None
        yield child.stdin, child.stdout


def render_pages() -> None:
    while True:
        try:
            svg = load(sys.stdin.buffer)
        except EOFError:
            return
        try:
            result: bytes | Exception = rasterize_page(svg)
        except Exception as exc:  # noqa: BLE001 - forward the failure to the exporter
            result = exc
        try:
            send(sys.stdout.buffer, result)
        except BrokenPipeError:
            return


if __name__ == "__main__":
    render_pages()
