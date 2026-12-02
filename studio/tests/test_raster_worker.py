"""Regression checks for the raster subprocess lifecycle and error delivery."""

import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from pickle import load
from threading import Event, Timer
from typing import Any

import pytest
import verovio

from arrangement.engine import render_arrangement
from arrangement.score import raster
from arrangement.score.export import ExportError
from rearrange_studio.service import ArrangementRequest, StudioService
from rearrange_studio.store import read
from tests.test_score_raster import lineup, session


def record_worker(monkeypatch: pytest.MonkeyPatch) -> list[subprocess.Popen[bytes]]:
    children: list[subprocess.Popen[bytes]] = []

    def start(args: list[str], *, stdin: int, stdout: int) -> subprocess.Popen[bytes]:
        child = subprocess.Popen(args, stdin=stdin, stdout=stdout, stderr=subprocess.PIPE)
        children.append(child)
        return child

    monkeypatch.setattr(raster, "Popen", start)
    return children


@pytest.mark.parametrize("interrupt", [False, True], ids=["exception", "sigint"])
def test_aborted_export_kills_and_reaps_stopped_worker(
    monkeypatch: pytest.MonkeyPatch, interrupt: bool
) -> None:
    children = record_worker(monkeypatch)
    rescued = Event()

    def rescue() -> None:
        child = children[0]
        if child.poll() is None:
            rescued.set()
            child.kill()

    timer = Timer(3, rescue)
    try:
        with pytest.raises(KeyboardInterrupt if interrupt else ValueError), raster.page_worker():
            os.kill(children[0].pid, signal.SIGSTOP)
            timer.start()
            if interrupt:
                signal.raise_signal(signal.SIGINT)
            raise ValueError("export failure")
        assert children[0].returncode == -signal.SIGKILL
        assert not rescued.is_set()
    finally:
        timer.cancel()
        if children:
            rescue()
            children[0].wait(timeout=5)
            assert children[0].stderr is not None
            children[0].stderr.close()


def test_worker_handles_disconnected_result_pipe(monkeypatch: pytest.MonkeyPatch) -> None:
    children = record_worker(monkeypatch)
    with raster.page_worker() as (requests, results):
        # Keep a real consumer as the only reader, then simulate its abrupt death.
        with subprocess.Popen(
            [sys.executable, "-c", "import signal; signal.pause()"], stdin=results
        ) as consumer:
            results.close()
            consumer.kill()
            assert consumer.wait(timeout=5) == -signal.SIGKILL
        raster.send(requests, "<")
    child = children[0]
    assert child.stderr is not None
    with child.stderr:
        assert child.returncode == 0
        assert child.stderr.read() == b""


def test_child_ignores_sibling_modules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    worker = tmp_path / "raster.py"
    shutil.copyfile(raster.__file__, worker)
    for name in ("pickle.py", "resvg_py.py"):
        (tmp_path / name).write_text("raise RuntimeError('Unexpected sibling import')\n")
    monkeypatch.setattr(raster, "__file__", str(worker))
    svg = '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"/>'
    with raster.page_worker() as (requests, results):
        raster.send(requests, svg)
        assert load(results) == raster.rasterize_page(svg)


def test_cleanup_preserves_first_page_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reportlab.pdfgen.canvas import Canvas  # type: ignore[import-untyped]

    worker = tmp_path / "finish_after_page.py"
    worker.write_text(
        "from pickle import dump, load\n"
        "from sys import stdin, stdout\n"
        "from resvg_py import svg_to_bytes\n"
        "dump(svg_to_bytes(svg_string=load(stdin.buffer), width=2480, "
        "background='#ffffff'), stdout.buffer)\n"
        "stdout.buffer.flush()\n"
    )
    monkeypatch.setattr(raster, "__file__", str(worker))
    children = record_worker(monkeypatch)
    render_svg = verovio.toolkit.renderToSVG

    def render(toolkit: Any, page: int) -> str:
        if page == 2:
            children[0].wait(timeout=5)
            return "<svg/>"
        return str(render_svg(toolkit, page))

    def fail(*args: Any, **kwargs: Any) -> None:
        raise ValueError("first page image failed")

    monkeypatch.setattr(verovio.toolkit, "renderToSVG", render)
    monkeypatch.setattr(Canvas, "drawImage", fail)
    service = StudioService(tmp_path / "library")
    key, folder = session(service, "Page cleanup")
    files = set(folder.iterdir())
    try:
        service.render(key, ArrangementRequest(1, lineup(), [])).future.result(timeout=30)
        state = service.detail(key)
        assert state["error"] == "Rehearsal export score.pdf: first page image failed"
        assert service.audit.events(key)[-1]["cause"] == "first page image failed"
        assert state["revision"] == 1
        assert set(folder.iterdir()) == files
    finally:
        service.jobs.close()
        for child in children:
            assert child.stderr is not None
            child.stderr.close()


@pytest.mark.parametrize("error_type", ["ValueError", "StateError", "EOFError"])
def test_worker_error_with_unpicklable_state_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error_type: str
) -> None:
    worker = tmp_path / "unpicklable_error.py"
    worker.write_text(
        "import builtins\n"
        "from runpy import run_path\n"
        "from threading import Lock\n"
        f"render = run_path({raster.__file__!r})['render_pages']\n"
        "class StateError(ValueError):\n"
        "    def __init__(self, message, context):\n"
        "        super().__init__(message)\n"
        "        self.context = context\n"
        "def fail(svg):\n"
        f"    kind = {error_type!r}\n"
        "    if kind == 'StateError':\n"
        "        raise StateError('Raster rejected the input', 'context')\n"
        "    error = getattr(builtins, kind)('Raster rejected the input')\n"
        "    error.lock = Lock()\n"
        "    raise error\n"
        "render.__globals__['rasterize_page'] = fail\n"
        "render()\n"
    )
    monkeypatch.setattr(raster, "__file__", str(worker))
    service = StudioService(tmp_path / "library")
    key, folder = session(service, "Worker error")
    files = set(folder.iterdir())
    try:
        service.render(key, ArrangementRequest(1, lineup(), [])).future.result(timeout=30)
        state = service.detail(key)
        assert state["error"] == "Rehearsal export score.pdf: Raster rejected the input"
        assert service.audit.events(key)[-1]["cause"] == "Raster rejected the input"
        assert state["revision"] == 1
        assert set(folder.iterdir()) == files
    finally:
        service.jobs.close()
    with pytest.raises(ExportError) as failure:
        render_arrangement(read(folder / "input.json"), lineup(), tmp_path / "direct")
    assert type(failure.value.__cause__).__name__ == error_type
    assert str(failure.value.__cause__) == "Raster rejected the input"
