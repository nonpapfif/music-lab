import fcntl
import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import soundfile as sf

from stem_separation import mvsep_batch as batch
from stem_separation import separation_orchestrator as runner
from stem_separation.runtime import file_sha256

Record = dict[str, Any]


def read(path: str | Path) -> Record:
    return json.loads(Path(path).read_text())


@pytest.fixture
def plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Record:
    source = tmp_path / "source.flac"
    sf.write(source, np.full((4410, 2), 0.25), 44100, subtype="PCM_16")
    layer = {"layer_id": "g", "presence": "confirmed"}
    mapping = tmp_path / "map.json"
    runner.save(mapping, {"source_id": "test", "revision": 1, "layers": [layer]})
    track = {
        "source_id": "test",
        "path": str(source),
        "sha256": file_sha256(source),
        "instrument_map": str(mapping),
        "instrument_map_revision": 1,
        "targets": [{"stem": "guitar", "target_layer_ids": ["g"]}],
    }
    template = tmp_path / "fallback.json"
    settings = {"sep_type": 31, "output_format": 2, "is_demo": 0}
    job = {"song": "song", "stem": "guitar", "settings": settings}
    runner.save(
        template,
        {"tracks": {"song": {"path": source.name}}, "jobs": [job], "download_residuals": False},
    )
    api = tmp_path / "api"
    monkeypatch.setenv("MCOPY_ASSETS_ROOT", str(tmp_path))
    monkeypatch.setattr(batch, "BASE", api)
    monkeypatch.setattr(batch, "STATE", api / "state.json")
    monkeypatch.setattr(batch, "PLAN_FILE", template)
    monkeypatch.setattr(batch, "read_token", Mock(return_value="fixture-token"))
    monkeypatch.setattr(batch, "keep_awake_until_exit", Mock())
    monkeypatch.setattr(runner, "keep_awake_until_exit", Mock())
    monkeypatch.setattr(runner, "module_command", Mock(return_value=["stub"]))
    return {
        "execution_order": "local_first",
        "tracks": {"song": track},
        "work_dir": str(tmp_path / "work"),
        "api_work_dir": str(api),
        "api_plan": str(tmp_path / "generated.json"),
        "api_fallback_plan": str(template),
        "local_jobs": [],
    }


@pytest.fixture
def session(monkeypatch: pytest.MonkeyPatch) -> Mock:
    client = Mock(headers={})
    monkeypatch.setattr(batch.requests, "Session", Mock(return_value=client))
    monkeypatch.setattr(batch.time, "sleep", Mock())
    return client


def response(**data: object) -> MagicMock:
    reply = MagicMock(status_code=200)
    reply.__enter__.return_value = reply
    reply.json.return_value = data
    return reply


def result(*stems: str) -> Record:
    return {"status": "done", "data": {"files": [{"type": s, "url": "mock:" + s} for s in stems]}}


def audio(plan: Record) -> MagicMock:
    reply = response()
    reply.iter_content.return_value = [Path(plan["tracks"]["song"]["path"]).read_bytes()]
    return reply


def test_retry_download_preserves_the_first_stem_and_submission(
    plan: Record, session: Mock, capsys: pytest.CaptureFixture[str]
) -> None:
    template = read(batch.PLAN_FILE)
    template["jobs"][0]["selected_outputs"] = ["guitar", "bass"]
    runner.save(batch.PLAN_FILE, template)
    batch.prepare()
    busy = MagicMock(status_code=503)
    session.post.return_value = response(success=True, data={"hash": "saved"})
    session.get.side_effect = [
        batch.requests.Timeout(),
        busy,
        response(success=True, data={}),
        response(status="waiting", data={"current_order": 1}),
        response(**result("guitar")),
        audio(plan),
    ]
    with pytest.raises(SystemExit) as failed:
        batch.run(1)
    assert failed.value.code == 1
    saved = read(batch.STATE)
    assert saved["status"] == "stopped" and saved["worker_pid"] is None
    assert "Selected output stems are missing" in saved["error"]
    assert not runner.workflow_worker_alive(batch.BASE / "worker.lock")
    busy.close.assert_called_once()
    first = saved["jobs"][0]["outputs"][0]
    assert first["sha256"] == file_sha256(Path(first["path"]))
    session.get.side_effect = [response(**result("guitar", "bass")), audio(plan)]
    batch.run()
    session.post.assert_called_once()
    assert session.get.call_args.args == ("mock:bass",)
    assert [row["stem"] for row in read(batch.STATE)["jobs"][0]["outputs"]] == ["guitar", "bass"]
    capsys.readouterr()
    batch.status()
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "complete" and summary["completed"] == 1
    assert summary["active"] == [] and not summary["error"]


def test_provider_rejection_is_terminal_and_releases_the_lock(plan: Record, session: Mock) -> None:
    batch.prepare()
    session.get.return_value = response(success=True)
    session.post.return_value = response(success=False, data={"message": "declined"})
    with pytest.raises(SystemExit):
        batch.run(1)
    batch.run(1)
    session.post.assert_called_once()
    state = read(batch.STATE)
    assert state["status"] == "stopped" and state["error"] == "declined"
    assert state["jobs"][0]["status"] == "rejected"
    assert not batch.can_submit(state, 1)
    assert not runner.workflow_worker_alive(batch.BASE / "worker.lock")


@pytest.mark.parametrize("change", ["source", "settings", "selection"])
def test_changed_request_stops_before_account_lookup(
    plan: Record, change: str, session: Mock
) -> None:
    batch.prepare()
    saved = read(batch.STATE)
    job = saved["jobs"][0]
    if change == "source":
        sf.write(plan["tracks"]["song"]["path"], np.full((4410, 2), 0.5), 44100)
    elif change == "settings":
        job["settings"]["sep_type"] = 32
    else:
        job["selected_outputs"] = ["guitar", "vocals"]
    with pytest.raises(RuntimeError, match="Prepared input has changed|matching input"):
        batch.submit(session, "fixture-token", saved, job, 1)
    session.get.assert_not_called()
    session.post.assert_not_called()
    assert read(batch.STATE)["jobs"][0]["status"] == "pending"


@pytest.mark.xfail(strict=True, raises=pytest.fail.Exception, reason="Download strips edge hyphens")
def test_prepare_refuses_a_selected_stem_that_cannot_match_a_result(plan: Record) -> None:
    template = read(batch.PLAN_FILE)
    template["jobs"][0]["selected_outputs"] = ["guitar", "bass-"]
    runner.save(batch.PLAN_FILE, template)
    with pytest.raises(RuntimeError):
        batch.prepare()


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="Last download leaves stale run state"
)
def test_resume_after_last_download_finalizes_without_resubmission(
    plan: Record, session: Mock
) -> None:
    batch.prepare()
    saved = read(batch.STATE)
    saved.update(status="running", worker_pid=100)
    job = saved["jobs"][0]
    job.update(status="done", hash="saved")
    session.get.return_value = audio(plan)
    batch.download(session, saved, job, result("guitar"))
    batch.run()
    if session.post.called:
        pytest.fail("Unexpected second submission")
    final = read(batch.STATE)
    assert (final["status"], final["worker_pid"]) == ("complete", None)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Startup error leaves stale workflow")
def test_unconfirmed_fallback_start_does_not_leave_workflow_running(
    plan: Record, session: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    batch.prepare()
    launch = Mock(return_value=Mock(returncode=0))
    monkeypatch.setattr(runner.subprocess, "run", launch)
    try:
        runner.run(plan, {}, max_paid_jobs=1)
    except RuntimeError as error:
        if "worker start is not confirmed" not in str(error):
            raise
    work = Path(plan["work_dir"])
    state = read(work / "workflow.json")
    if launch.call_count != 1 or runner.workflow_worker_alive(work / "workflow.lock"):
        pytest.fail("Expected a single startup attempt and a released lock")
    assert state["status"] != "running" and state["worker_pid"] is None


@pytest.fixture
def model(plan: Record) -> Record:
    track = plan["tracks"]["song"]
    work = Path(plan["work_dir"])
    job = {
        "id": "local",
        "song": "song",
        "model_id": "test",
        "input": track["path"],
        "input_sha256": track["sha256"],
        "output": str(work / "local"),
        "targets": ["guitar"],
    }
    plan["local_jobs"] = [job]
    return {"id": "test", "environment": "fake", "targets": ["guitar", "bass"], "assets": []}


def test_local_worker_failure_and_resume_verify_the_source_before_retry(
    plan: Record, model: Record, monkeypatch: pytest.MonkeyPatch
) -> None:
    track = plan["tracks"]["song"]
    work = Path(plan["work_dir"])
    worker = Mock(return_value=Mock(returncode=17))
    monkeypatch.setattr(runner.subprocess, "run", worker)
    runner.run(plan, {"test": model})
    state = read(work / "workflow.json")
    failed = state["jobs"]["local"]
    assert failed["status"] == "failed" and "exit code 17" in failed["error"]
    assert state["technical_status"] == "partial" and state["api_status"] == "budget_blocked"
    assert not runner.workflow_worker_alive(work / "workflow.lock")
    with pytest.raises(RuntimeError, match="Execution plan has changed"):
        runner.run({**plan, "api_plan": str(work / "edited.json")}, {"test": model})
    mapping = Path(track["instrument_map"])
    previous = read(mapping)
    runner.save(mapping, {**previous, "revision": 2})
    with pytest.raises(RuntimeError, match="Instrument map has changed"):
        runner.run(plan, {"test": model})
    runner.save(mapping, previous)
    sf.write(track["path"], np.full((4410, 2), -0.25), 44100)
    with pytest.raises(RuntimeError, match="Prepared input has changed"):
        runner.run(plan, {"test": model})
    worker.assert_called_once()
    assert read(work / "workflow.json") == state


def test_preflight_identifies_missing_assets_and_rejects_bad_clock(
    plan: Record, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = tmp_path / "registry.json"
    first = {"id": "ready", "environment": "test", "assets": []}
    second = {"id": "missing", "environment": "other", "assets": []}
    runner.save(registry, {"models": [first, second]})
    interpreter = tmp_path / "environments/test/bin/python"
    interpreter.parent.mkdir(parents=True)
    interpreter.touch()
    path = tmp_path / "plan.json"
    runner.save(path, {**plan, "registry": str(registry)})
    monkeypatch.setattr(sys, "argv", ["separation", "check", "--plan", str(path)])
    runner.main()
    preflight = Path(plan["work_dir"]) / "preflight.json"
    checked = read(preflight)
    assert (checked["ready"], checked["total"]) == (1, 2)
    assert checked["models"][1]["missing"] == [str(tmp_path / "environments/other/bin/python")]
    sf.write(plan["tracks"]["song"]["path"], np.full((4410, 2), 0.25), 48000)
    with pytest.raises(RuntimeError, match="Invalid prepared input: song"):
        runner.main()
    assert read(preflight) == checked


@pytest.mark.parametrize("remaining", [False, True])
def test_resume_skips_only_verified_stems_of_an_interrupted_local_job(
    plan: Record, model: Record, monkeypatch: pytest.MonkeyPatch, remaining: bool
) -> None:
    job = plan["local_jobs"][0]
    track = plan["tracks"]["song"]
    if remaining:
        job["targets"].append("bass")
        track["targets"].append({"stem": "bass", "target_layer_ids": ["b"]})
        mapping = Path(track["instrument_map"])
        layers = read(mapping)
        layers["layers"].append({"layer_id": "b", "presence": "confirmed"})
        runner.save(mapping, layers)
        template = read(batch.PLAN_FILE)
        template["jobs"].append({**template["jobs"][0], "stem": "bass"})
        runner.save(batch.PLAN_FILE, template)
    folder = Path(job["output"])
    folder.mkdir(parents=True)
    flac = folder / "guitar.flac"
    sf.write(flac, np.full((4410, 2), 0.125), 44100)
    mp3 = runner.make_mp3(flac)
    saved = {
        "stem": "guitar",
        "flac": str(flac),
        "flac_sha256": file_sha256(flac),
        "mp3": str(mp3),
        "mp3_sha256": file_sha256(mp3),
    }
    identity = {"model_sha256": runner.model_sha256(model), "input_sha256": track["sha256"]}
    runner.save(folder / "job.json", {**job, **identity})
    checkpoint = {**identity, "status": "running", "outputs": [saved]}
    state = Path(plan["work_dir"]) / "workflow.json"
    runner.save(state, {"status": "running", "jobs": {"local": checkpoint}})
    worker = Mock(return_value=Mock(returncode=9))
    monkeypatch.setattr(runner.subprocess, "run", worker)
    runner.run(plan, {"test": model})
    resumed = read(state)
    assert resumed["jobs"]["local"]["outputs"] == [saved]
    assert flac.samefile(state.parent / "by-part/song/guitar/test.flac")
    if remaining:
        worker.assert_called_once()
        assert read(folder / "job.json")["selected_outputs"] == ["bass"]
        assert resumed["api_fallback_targets"] == [{"song": "song", "stem": "bass"}]
    else:
        worker.assert_not_called()
        assert resumed["jobs"]["local"]["status"] == "complete"
        assert resumed["technical_status"] == "complete"


@pytest.mark.parametrize("condition", ["valid", "changed", "settings", "scope", "unbound"])
def test_saved_fallback_requires_matching_request_scope_and_audio(
    plan: Record, session: Mock, condition: str
) -> None:
    batch.prepare()
    state = read(batch.STATE)
    job = state["jobs"][0]
    job.update(hash="saved", status="done")
    session.get.return_value = audio(plan)
    batch.download(session, state, job, result("guitar"))
    state["status"] = "complete"
    path = Path(job["outputs"][0]["path"])
    if condition == "changed":
        sf.write(path, np.full((4410, 2), 0.5), 44100)
    elif condition == "settings":
        job["settings"]["sep_type"] = 33
    elif condition == "scope":
        state["download_residuals"] = True
    elif condition == "unbound":
        del job["outputs"][0]["sha256"]
    batch.save(state)
    runner.run(plan, {})
    work = Path(plan["work_dir"])
    saved = read(work / "workflow.json")
    delivered = list((work / "by-part").rglob("*.flac"))
    assert saved["worker_pid"] is None
    if condition == "valid":
        assert saved["technical_status"] == "complete"
        assert len(delivered) == 1 and delivered[0].samefile(path)
    else:
        assert saved["technical_status"] == "partial" and not delivered
    session.post.assert_not_called()


@pytest.mark.parametrize(
    ("fault", "error"),
    [
        ("rate", "Unexpected audio format"),
        ("short", "duration"),
        ("silent", "silent"),
        ("format", "FLAC PCM 16-bit"),
        ("nan", "Non-finite"),
        ("hash", "content differs"),
    ],
)
def test_fallback_validation_checks_decoded_audio_and_digest(
    tmp_path: Path, fault: str, error: str
) -> None:
    path = tmp_path / "output.flac"
    samples = np.full((4410, 2), 0.25)
    if fault == "nan":
        samples[-1, 1] = np.nan
        sf.write(path, samples, 44100, format="WAV", subtype="FLOAT")
    else:
        if fault == "silent":
            samples.fill(0)
        rate = 48000 if fault == "rate" else 44100
        sf.write(path, samples, rate, subtype="PCM_24" if fault == "format" else "PCM_16")
    expected = {"frames": 4852 if fault == "short" else 4410}
    with pytest.raises(RuntimeError, match=error):
        batch.validate_output(path, expected, "0" * 64 if fault == "hash" else None)


def test_batch_lock_blocks_run_and_preserves_prepared_state(plan: Record, session: Mock) -> None:
    batch.prepare()
    before = batch.STATE.read_bytes()
    lock_path = batch.BASE / "worker.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(RuntimeError, match="already running"):
            batch.run(1)
        assert runner.workflow_worker_alive(lock_path)
    assert not runner.workflow_worker_alive(lock_path)
    assert batch.STATE.read_bytes() == before
    session.get.assert_not_called()
    session.post.assert_not_called()


@pytest.mark.parametrize("fault", ["timeout", "http", "json"])
def test_provider_read_errors_are_bounded_and_leave_no_submission(
    plan: Record, session: Mock, fault: str
) -> None:
    batch.prepare()
    if fault == "timeout":
        session.get.side_effect = batch.requests.Timeout()
        message = "five attempts"
    elif fault == "http":
        session.get.return_value = MagicMock(status_code=403)
        message = "HTTP 403"
    else:
        session.get.return_value = response()
        session.get.return_value.json.side_effect = ValueError
        message = "invalid JSON"
    with pytest.raises(SystemExit):
        batch.run(1)
    assert session.get.call_count == (5 if fault == "timeout" else 1)
    assert message in read(batch.STATE)["error"]
    session.post.assert_not_called()


@pytest.mark.parametrize("fault", ["none", "hash", "clock", "settings", "mp3"])
def test_reused_stem_is_bound_to_its_audio_and_model_settings(
    plan: Record, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    flac = tmp_path / "guitar.flac"
    sf.write(flac, np.full((4410, 2), 0.125), 22050 if fault == "clock" else 44100)
    settings = read(batch.PLAN_FILE)["jobs"][0]["settings"]
    plan["reused_outputs"] = [
        {
            "song": "song",
            "stem": "guitar",
            "input_sha256": plan["tracks"]["song"]["sha256"],
            "model_settings": {} if fault == "settings" else settings,
            "flac": str(flac),
            "flac_sha256": "0" * 64 if fault == "hash" else file_sha256(flac),
            "mp3": str(flac.with_suffix(".mp3")),
        }
    ]
    if fault == "mp3":
        monkeypatch.setattr(runner, "make_mp3", Mock(side_effect=OSError("codec unavailable")))
    runner.run(plan, {})
    path = Path(plan["work_dir"]) / "workflow.json"
    saved = read(path)
    if fault == "none":
        encoder = Mock(side_effect=AssertionError("Unexpected re-encode"))
        monkeypatch.setattr(runner.subprocess, "run", encoder)
        runner.run(plan, {})
        assert read(path)["reused_outputs"] == saved["reused_outputs"]
        assert saved["technical_status"] == "complete" and saved["api_status"] == "not_needed"
        assert saved["reused_outputs"][0]["mp3_sha256"] == file_sha256(flac.with_suffix(".mp3"))
    elif fault == "mp3":
        assert "Could not restore MP3" in saved["error"]
        assert not Path(plan["api_plan"]).exists()
    else:
        assert saved["reused_outputs"] == []
        assert saved["api_fallback_targets"] == [{"song": "song", "stem": "guitar"}]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"settings": {"sep_type": True}}, "explicit integer"),
        ({"settings": {"sep_type": 31, "unknown": 0}}, "Unknown request field"),
        ({"settings": {"sep_type": 31, "output_format": 1}}, "FLAC 16-bit"),
        ({"selected_outputs": ["guitar", "guitar"]}, "Invalid selected"),
        ({"selected_outputs": ["bass"]}, "Invalid selected"),
        ({"song": "absent"}, "unknown song"),
    ],
)
def test_invalid_api_jobs_never_publish_a_batch(plan: Record, change: Record, message: str) -> None:
    template = read(batch.PLAN_FILE)
    template["jobs"][0].update(change)
    runner.save(batch.PLAN_FILE, template)
    with pytest.raises(RuntimeError, match=message):
        batch.prepare()
    assert not batch.STATE.exists()


def test_interrupted_download_discards_staging_and_reuses_job_hash(
    plan: Record, session: Mock
) -> None:
    batch.prepare()
    saved = read(batch.STATE)
    job = saved["jobs"][0]
    job.update(status="waiting", hash="existing")
    batch.save(saved)
    broken = response()
    broken.iter_content.side_effect = batch.requests.ConnectionError()
    ready = response(**result("guitar"))
    session.get.side_effect = [ready, broken, ready, audio(plan)]
    with pytest.raises(SystemExit):
        batch.run()
    assert "Download interrupted" in read(batch.STATE)["error"]
    assert not list((batch.BASE / "song").glob(".download-*"))
    assert not (batch.BASE / "song/guitar.flac").exists()
    batch.run()
    final = read(batch.STATE)
    assert final["status"] == "complete" and final["jobs"][0]["hash"] == "existing"
    session.post.assert_not_called()
