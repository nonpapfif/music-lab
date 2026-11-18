import json
from pathlib import Path
from threading import Event

import pytest
from fastapi.testclient import TestClient

from rearrange_studio import service as studio_service
from rearrange_studio.server import create_app, serve_file
from rearrange_studio.service import ArrangementRequest, Edit, StudioService
from rearrange_studio.store import read
from rearrange_studio.workflow import presets
from studio import main


def test_historical_server_imports_use_studio_implementation() -> None:
    from studio_server import create_app as previous_create_app
    from studio_server import serve_file as previous_serve_file

    assert previous_create_app is create_app
    assert previous_serve_file is serve_file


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
        before = set(tmp_path.iterdir())
        with pytest.raises(RuntimeError, match="queue"):
            service.demo()
        from io import BytesIO

        from rearrange_studio.service import AnalysisOptions, Recording

        stream = BytesIO(b"unread upload")
        with pytest.raises(RuntimeError, match="queue"):
            service.import_audio(Recording("reference.wav", stream), [], AnalysisOptions())
        assert stream.tell() == 0
        assert set(tmp_path.iterdir()) == before
        assert len(service.library()) == 4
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
    from rearrange_studio.demo import demo_source
    from rearrange_studio.service import AnalysisOptions, Recording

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
        service.reanalyze(job.key, 2, AnalysisOptions("dsp", 3, 100, 0.3, 4)).future.result(
            timeout=30
        )
        second = service.detail(job.key)
        assert second["revision"] == 3, second["error"]
        assert second["analysis_id"] != state["analysis_id"]
        assert second["document"]["beats_per_bar"] == 3
        assert second["document"]["first_downbeat"]["seconds"] == pytest.approx(0.3)
        assert service.repo.artifact(job.key, "source.json", variant["id"]) == old_source
        assert old_audio.is_file()
        assert second["arrangements"] == first["arrangements"]
        assert second["document"]["steps_per_beat"] == 4
        assert len(second["analyses"]) == 2
        for archived in second["analyses"]:
            midi = service.repo.analysis_file(job.key, archived["id"], "mix")
            assert midi.read_bytes().startswith(b"MThd")
        with pytest.raises(KeyError):
            service.repo.analysis_file(job.key, first["analysis_id"], "../session.json")
        assert (old_source.parent / read(old_source)["tracks"][0]["midi_path"]).resolve().is_file()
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


@pytest.mark.parametrize("failure", ["audit", "state", "submit"])
def test_failed_job_admission_can_be_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    from unittest.mock import Mock

    service = StudioService(tmp_path)
    job = service.demo()
    job.future.result(timeout=20)
    request = ArrangementRequest(1, presets()["two-keys"], [])
    owner, attr = {
        "audit": (service.audit, "record"),
        "state": (service.repo, "update"),
        "submit": (service.jobs.workers, "submit"),
    }[failure]
    with monkeypatch.context() as swap:
        swap.setattr(owner, attr, Mock(side_effect=OSError("Storage unavailable")))
        with pytest.raises(OSError, match="Storage unavailable"):
            service.render(job.key, request)
    assert not service.jobs.active
    assert not service.jobs.reserved
    service.render(job.key, request).future.result(timeout=60)
    assert service.detail(job.key)["revision"] == 2
    service.jobs.close()


def test_partial_bar_rejects_padded_notes_and_audits(tmp_path: Path) -> None:
    from rearrange_studio.store import save

    app = create_app(tmp_path)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        service = app.state.sessions
        job = service.demo()
        job.future.result(timeout=20)
        state = service.detail(job.key)
        path = service.repo.folder(job.key) / state["source"]
        source = read(path)
        source["timeline"][-1]["cell_starts"] = [source["timeline"][-1]["start"]]
        source["phrases"] = [p for p in source["phrases"] if p["bar"] != 8] + [
            {
                "id": "tail",
                "bar": 8,
                "required": True,
                "role": "melody",
                "level": 1,
                "cells": [[], [], [], []],
                "cell_states": ["rest", "padding", "padding", "padding"],
            }
        ]
        save(path, source)
        original = path.read_bytes()
        payload = {
            "revision": 1,
            "profile": presets()["two-keys"],
            "edits": [{"bar": 8, "id": "tail", "required": True, "cells": [[], [], [], [60]]}],
        }
        rejected = client.post(f"/api/runs/{job.key}/arrange", json=payload)
        assert rejected.status_code == 422 and "padding" in rejected.json()["detail"]
        assert path.read_bytes() == original and service.detail(job.key)["revision"] == 1
        assert any("padding" in str(event["message"]) for event in service.audit.events(job.key))
        from rearrange_studio.workflow import apply_edit

        phrase = source["phrases"][-1]
        apply_edit(phrase, [[60], [], [], []], 4, 1)
        assert phrase["cell_states"] == ["pitched", "padding", "padding", "padding"]


def test_backing_staff_and_practice_manifest_preserve_same_owner(tmp_path: Path) -> None:
    from rearrange_studio.store import save

    service = StudioService(tmp_path)
    try:
        job = service.demo()
        job.future.result(timeout=20)
        state = service.detail(job.key)
        folder = service.repo.folder(job.key)
        source = read(folder / state["source"])
        source["phrases"].append(
            {
                **source["phrases"][0],
                "id": "support",
                "role": "backing",
                "cells": [[60], [], [], []],
            }
        )
        save(folder / state["source"], source)
        profile = presets()["two-keys"]
        profile["players"][0].update(can_sing_backing=True, backing_range=[48, 72], backing_level=3)
        service.render(job.key, ArrangementRequest(1, profile, [])).future.result(timeout=60)
        variant = service.detail(job.key)["arrangements"][0]
        owner = profile["players"][0]["id"]
        assert variant["staves"]["P4"] == {"owner": owner, "name": f"{owner} (backing vocals)"}
        report = read(service.repo.artifact(job.key, "review.json", variant["id"]))
        assert {
            r["phrase"] for r in report["decisions"] if r["owner"] == owner and r["bar"] == 1
        } >= {"support", "pulse"}
        assert len(report["practice_tracks"]) == len(variant["players"]) == 3
        old = service.repo.state(job.key)
        del old["arrangements"][0]["staves"]
        save(folder / "session.json", old)
        assert service.detail(job.key)["arrangements"][0]["staves"] == variant["staves"]
        assert "staves" not in service.repo.state(job.key)["arrangements"][0]
    finally:
        service.jobs.close()
