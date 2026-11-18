import json
from pathlib import Path
from threading import Event

import pytest
from fastapi.testclient import TestClient

import studio_service
from session_store import read
from studio import main
from studio_server import create_app
from studio_service import ArrangementRequest, Edit, StudioService
from workflow import presets


def test_repository_revision_and_failure_survive_restart(tmp_path: Path) -> None:
    service = StudioService(tmp_path)
    demo = service.demo()
    demo.future.result(timeout=30)
    state = service.detail(demo.key)
    source = service.repo.folder(demo.key) / state["source"]
    original = source.read_bytes()
    change: Edit = {"bar": 2, "id": "tail", "cells": [[52], [], [], []], "required": True}
    profile = presets()["two-keys"]
    job = service.render(demo.key, ArrangementRequest(1, profile, [change]))
    job.future.result(timeout=60)
    revised = service.detail(demo.key)
    assert revised["status"] == "ready", revised["error"]
    record = revised["arrangements"][0]
    score = service.repo.artifact(demo.key, "score.pdf", record["id"])
    assert score.read_bytes().startswith(b"%PDF")
    with pytest.raises(RuntimeError):
        service.render(demo.key, ArrangementRequest(1, profile, []))
    bad = service.render(demo.key, ArrangementRequest(2, {}, []))
    bad.future.result(timeout=30)
    service.jobs.close()
    restored = StudioService(tmp_path)
    failed = restored.detail(demo.key)
    assert failed["status"] == "failed"
    assert failed["revision"] == 2
    assert source.read_bytes() == original
    assert record == failed["arrangements"][0]
    repaired = restored.render(demo.key, ArrangementRequest(2, presets()["two-guitars"], []))
    repaired.future.result(timeout=60)
    assert restored.detail(demo.key)["revision"] == 3
    restored.jobs.close()
    events = [json.loads(s) for s in (tmp_path / "audit.jsonl").read_text().splitlines()]
    assert any(e["status"] == "failed" and e["error_type"] for e in events)
    assert [e["revision"] for e in events if e["status"] == "ready"] == [1, 2, 3]


def test_queue_and_duplicate_rejection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gate = Event()
    service = StudioService(tmp_path)

    def fake(directory: Path, state: dict) -> dict:
        assert gate.wait(timeout=15)
        return {"revision": 1}

    monkeypatch.setattr(studio_service, "analyze", fake)
    jobs = [service.demo() for _ in range(4)]
    try:
        with pytest.raises(RuntimeError):
            service.retry(jobs[0].key)
        with pytest.raises(RuntimeError, match="queue"):
            service.demo()
    finally:
        gate.set()
        service.jobs.close()


def test_web_upload_files_and_audited_errors(tmp_path: Path) -> None:
    app = create_app(tmp_path)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert client.get("/").status_code == 200
        assert client.get("/api/profiles").json()["six-piece"]["players"]
        assert client.post("/api/runs", files={"audio": ("bad.exe", b"x")}).status_code == 422
        assert client.post("/api/demo", headers={"Origin": "http://unknown.com"}).status_code == 403
        assert client.get("/api/runs/unknown").status_code == 404
        assert client.post("/api/client-error", json={"message": "Invalid step"}).status_code == 202
        job = app.state.sessions.demo()
        job.future.result(timeout=30)
        prefix = f"/api/runs/{job.key}"
        audio = client.get(prefix + "/media/Reference", headers={"Range": "bytes=0-3"})
        assert audio.status_code == 206 and audio.content == b"RIFF"
        assert client.get(prefix + "/variants/unknown/session.json").status_code == 404
        assert (
            client.post(prefix + "/arrange", json={"revision": 0, "profile": {}}).status_code == 409
        )
        assert client.get(prefix).json()["document"]["title"] == "Window Steps"
    operations = {
        json.loads(s)["operation"] for s in (tmp_path / "audit.jsonl").read_text().splitlines()
    }
    assert {"ui", "http", "lookup", "operation", "import"}.issubset(operations)


def test_cli_input_failure_is_audited(tmp_path: Path) -> None:
    library = tmp_path / "library"
    assert main(["run", str(tmp_path / "missing.wav"), str(library)]) == 1
    assert read(library / "audit.jsonl")["operation"] == "cli"


def test_uploaded_audio_reanalysis_keeps_published_variant(tmp_path: Path) -> None:
    from studio_demo import demo_source
    from studio_service import AnalysisOptions, Recording

    sample = tmp_path / "sample"
    sample.mkdir()
    demo_source(sample)
    service = StudioService(tmp_path / "library")
    options = AnalysisOptions("dsp", 4, 104, 0.125)
    with (sample / "reference.wav").open("rb") as stream:
        job = service.import_audio(Recording("Passage.wav", stream), [], options)
    try:
        job.future.result(timeout=30)
        state = service.detail(job.key)
        assert state["status"] == "ready", state["error"]
        assert state["document"]["first_downbeat"]["seconds"] == pytest.approx(0.125)
        service.render(job.key, ArrangementRequest(1, presets()["two-keys"], [])).future.result(
            timeout=60
        )
        first = service.detail(job.key)
        assert first["revision"] == 2, first["error"]
        variant = first["arrangements"][0]
        old_source = service.repo.artifact(job.key, "source.json", variant["id"])
        old_audio = (old_source.parent / read(old_source)["mix_path"]).resolve()
        assert old_audio.is_file()
        service.reanalyze(job.key, 2, AnalysisOptions("dsp", 3, 100, 0.3)).future.result(timeout=30)
        second = service.detail(job.key)
        assert second["revision"] == 3, second["error"]
        assert second["analysis_id"] != state["analysis_id"]
        assert second["document"]["beats_per_bar"] == 3
        assert second["document"]["first_downbeat"]["seconds"] == pytest.approx(0.3)
        assert service.repo.artifact(job.key, "source.json", variant["id"]) == old_source
        assert old_audio.is_file()
        assert second["arrangements"] == first["arrangements"]
    finally:
        service.jobs.close()


def test_chained_stage_failure_records_cause_and_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = StudioService(tmp_path)
    original = studio_service.analyze

    def fail(directory: Path, state: dict) -> dict:
        try:
            raise OSError("File unavailable at /secret/path.wav")
        except OSError as exc:
            raise RuntimeError("Decode failed") from exc

    monkeypatch.setattr(studio_service, "analyze", fail)
    job = service.demo()
    job.future.result(timeout=5)
    assert service.jobs.state(job.key)["revision"] == 0
    event = service.audit.events(job.key)[-1]
    assert event["cause"] == "File unavailable at [path]"
    assert event["error_type"] == "RuntimeError"
    monkeypatch.setattr(studio_service, "analyze", original)
    service.retry(job.key).future.result(timeout=20)
    assert service.jobs.state(job.key)["revision"] == 1
    service.jobs.close()
