"""Rasterize score pages in a subprocess scoped to one export."""

import builtins
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from pickle import HIGHEST_PROTOCOL, dump, load
from subprocess import PIPE, Popen
from typing import IO


def rasterize_page(svg: str) -> bytes:
    from resvg_py import svg_to_bytes

    return svg_to_bytes(svg_string=svg, width=2480, background="#ffffff")


def send(stream: IO[bytes], value: str | bytes | tuple[str, str]) -> None:
    # Both ends of the private pipe belong to this module.
    dump(value, stream, protocol=HIGHEST_PROTOCOL)
    stream.flush()


def receive(stream: IO[bytes]) -> bytes:
    try:
        result = load(stream)
    except EOFError as exc:
        raise RuntimeError("Score rasterizer exited before returning a page.") from exc
    if isinstance(result, tuple):
        name, message = result
        error_type = getattr(builtins, name, None)
        if isinstance(error_type, type) and issubclass(error_type, Exception):
            try:
                error = error_type(message)
            except (TypeError, ValueError):
                pass
            else:
                if str(error) == message:
                    raise error
        # Some exception constructors require extra state; preserve their text and name.
        raise type(name, (RuntimeError,), {})(message)
    return result


@contextmanager
def page_worker() -> Iterator[tuple[IO[bytes], IO[bytes]]]:
    child = Popen([sys.executable, "-I", str(Path(__file__).resolve())], stdin=PIPE, stdout=PIPE)
    assert child.stdin is not None and child.stdout is not None
    try:
        yield child.stdin, child.stdout
        child.stdin.close()
        child.stdout.close()
        child.wait()
    except BaseException:
        with suppress(OSError):
            child.kill()
        with suppress(OSError):
            child.wait()
        raise
    finally:
        # A failed write can leave bytes buffered for close() to flush.
        with suppress(OSError):
            child.stdin.close()
        with suppress(OSError):
            child.stdout.close()


def render_pages() -> None:
    while True:
        try:
            svg = load(sys.stdin.buffer)
        except EOFError:
            return
        try:
            result: bytes | tuple[str, str] = rasterize_page(svg)
        except Exception as exc:  # noqa: BLE001 - forward the failure to the exporter
            result = (type(exc).__name__, str(exc))
        try:
            send(sys.stdout.buffer, result)
        except BrokenPipeError:
            # The parent closed the pipe; avoid another flush at interpreter shutdown.
            os._exit(0)


if __name__ == "__main__":
    render_pages()
