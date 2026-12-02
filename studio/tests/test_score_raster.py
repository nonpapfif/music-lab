"""Verify multi-page PDF failures and Studio variant isolation."""

import hashlib
import shutil
import uuid
from pathlib import Path
from threading import Barrier
from typing import Any

import pytest
import verovio
from pypdf import PdfReader

from arrangement.score import raster
from arrangement.score.notation import PdfEngraver
from rearrange_studio.service import ArrangementRequest, Edit, StudioService
from rearrange_studio.store import Data, save
from rearrange_studio.workflow import presets


def session(service: StudioService, title: str) -> tuple[str, Path]:
    key = uuid.uuid4().hex
    folder, _ = service.repo.create(title, key)
    save(
        folder / "input.json",
        {
            "title": title,
            "tempo": 120,
            "phrases": [
                {
                    "id": f"line-{bar}",
                    "bar": bar,
                    "cells": [[60], [], [62], []],
                    "role": "melody",
                    "required": True,
                    "level": 2,
                }
                for bar in range(1, 18)
            ],
        },
    )
    service.repo.update(
        folder, source="input.json", analysis_id=uuid.uuid4().hex, status="ready", revision=1
    )
    return key, folder


def lineup() -> Data:
    return {
        "name": "Voice",
        "players": [presets()["six-piece"]["players"][0]],
    }


@pytest.mark.parametrize("stop_worker", [False, True])
def test_second_page_failure_discards_unpublished_variant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop_worker: bool
) -> None:
    service = StudioService(tmp_path)
    key, folder = session(service, "Page failure")
    profile = lineup()
    try:
        service.render(key, ArrangementRequest(1, profile, [])).future.result(timeout=30)
        before = service.detail(key)
        first = before["arrangements"][0]["id"]
        score = service.repo.artifact(key, "score.pdf", first)
        original = score.read_bytes()
        assert len(PdfReader(score).pages) == 2
        files = set(folder.iterdir())
        with monkeypatch.context() as patch:
            if stop_worker:
                worker = tmp_path / "stopped_worker.py"
                worker.write_text(
                    "from pickle import dump, load\n"
                    "from sys import stdin, stdout\n"
                    "from resvg_py import svg_to_bytes\n"
                    "svg = load(stdin.buffer)\n"
                    "dump(svg_to_bytes(svg_string=svg, width=2480, background='#ffffff'), "
                    "stdout.buffer)\n"
                    "stdout.buffer.flush()\n"
                    "load(stdin.buffer)\n"
                    "raise SystemExit(9)\n"
                )
                patch.setattr(raster, "__file__", str(worker))
                message = "Score rasterizer exited before returning a page."
            else:
                render_svg = verovio.toolkit.renderToSVG

                def invalid_second_page(toolkit: Any, page: int) -> str:
                    return "<" if page == 2 else str(render_svg(toolkit, page))

                patch.setattr(verovio.toolkit, "renderToSVG", invalid_second_page)
                message = "Rehearsal export score.pdf: invalid name token at 1:2"
            service.render(key, ArrangementRequest(2, profile, [])).future.result(timeout=30)
        failed = service.detail(key)
        assert failed["status"] == "failed"
        assert message in failed["error"]
        assert failed["revision"] == before["revision"] == 2
        assert failed["source"] == before["source"]
        assert failed["arrangements"] == before["arrangements"]
        assert set(folder.iterdir()) == files
        assert score.read_bytes() == original
        events = service.audit.events(key)
        assert events[-1]["status"] == "failed"
        assert events[-1]["operation"] == "rendering"
        assert events[-1]["error_type"] == "ExportError"
        service.render(key, ArrangementRequest(2, profile, [])).future.result(timeout=30)
        assert service.detail(key)["revision"] == 3
    finally:
        service.jobs.close()


def test_parallel_sessions_and_changed_revision_have_complete_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = StudioService(tmp_path)
    first, folder = session(service, "First arrangement")
    second, _ = session(service, "Second arrangement")
    barrier = Barrier(2)
    page_svg = PdfEngraver._page_svg

    def synchronize(engraver: PdfEngraver, page: int, drum_staves: set[str]) -> str:
        if page == 1 and engraver.toolkit.getPageCount() == 2:
            barrier.wait(timeout=15)
        return page_svg(engraver, page, drum_staves)

    profile = lineup()
    try:
        with monkeypatch.context() as patch:
            patch.setattr(PdfEngraver, "_page_svg", synchronize)
            first_job = service.render(first, ArrangementRequest(1, profile, []))
            assert service.detail(first)["status"] == "rendering"
            with pytest.raises(RuntimeError, match="Session changed"):
                service.render(first, ArrangementRequest(1, profile, []))
            second_job = service.render(second, ArrangementRequest(1, profile, []))
            first_job.future.result(timeout=30)
            second_job.future.result(timeout=30)
        for key, title in ((first, "First arrangement"), (second, "Second arrangement")):
            state = service.detail(key)
            assert state["status"] == "ready", state["error"]
            variant_id = state["arrangements"][0]["id"]
            path = service.repo.artifact(key, "score.pdf", variant_id)
            assert title in PdfReader(path).pages[0].extract_text()

        old = folder / service.detail(first)["arrangements"][0]["id"]
        prior_midi = (old / "guide.mid").read_bytes()
        (old / "score.pdf").write_bytes(b"damaged")
        (old / "guide.mid").unlink()
        edit: Edit = {"bar": 2, "id": "line-2", "cells": [[64], [], [65], []], "required": True}
        service.render(first, ArrangementRequest(2, profile, [edit])).future.result(timeout=30)
        state = service.detail(first)
        assert state["status"] == "ready", state["error"]
        current = state["arrangements"][-1]
        new = folder / current["id"]
        assert current["files"] == state["arrangements"][0]["files"]
        assert (new / "guide.mid").read_bytes() != prior_midi
        hashes = {
            name: hashlib.sha256((new / name).read_bytes()).digest() for name in current["files"]
        }
        shutil.rmtree(old)
        for name, digest in hashes.items():
            assert (
                hashlib.sha256(
                    service.repo.artifact(first, name, current["id"]).read_bytes()
                ).digest()
                == digest
            )
    finally:
        service.jobs.close()
