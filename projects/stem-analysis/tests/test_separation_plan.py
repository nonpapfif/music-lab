import fcntl
import json
import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from stem_separation import separation_orchestrator as orchestrator
from stem_separation.separation_model_worker import file_sha256


def test_status_uses_the_workflow_lock_without_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    base = tmp_path / "work"
    registry = tmp_path / "models.json"
    registry.write_text('{"models": []}')
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            {
                "work_dir": str(base),
                "api_work_dir": str(base / "api"),
                "registry": str(registry),
                "execution_order": "local_first",
            }
        )
    )
    monkeypatch.setattr(sys, "argv", ["separation_orchestrator", "status", "--plan", str(plan)])
    common = {"api": "not_started", "reused_outputs": 0, "technical_status": None}

    orchestrator.main()
    assert not base.exists()
    assert json.loads(capsys.readouterr().out) == {
        **common,
        "status": "prepared",
        "local_jobs": {},
        "worker_alive": False,
    }

    base.mkdir()
    state = base / "workflow.json"
    state.write_text(
        json.dumps(
            {
                "status": "running",
                "worker_pid": os.getpid(),
                "jobs": {"job": {"status": "complete"}},
            }
        )
    )
    before = state.read_bytes()
    expected = {**common, "status": "running", "local_jobs": {"complete": 1}}
    lock_path = base / "workflow.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        orchestrator.main()
        assert json.loads(capsys.readouterr().out) == {**expected, "worker_alive": True}
        with lock_path.open("r") as other, pytest.raises(BlockingIOError):
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)

    orchestrator.main()
    assert json.loads(capsys.readouterr().out) == {**expected, "worker_alive": False}
    assert state.read_bytes() == before
    assert sorted(base.iterdir()) == [state, lock_path]


@pytest.mark.parametrize("saved", [False, True])
@pytest.mark.parametrize("separate_jobs", [False, True])
def test_plan_stops_before_writing_over_aliased_stems(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, saved: bool, separate_jobs: bool
) -> None:
    source = tmp_path / "input.flac"
    source.write_bytes(b"fake input")
    mapping = tmp_path / "instrument-map.json"
    mapping.write_text(
        '{"revision": 1, "source_id": "test", "layers": '
        '[{"layer_id": "strings", "presence": "confirmed"}]}'
    )
    digest = file_sha256(source)
    plan: dict[str, Any] = {
        "work_dir": str(tmp_path),
        "execution_order": "local_first",
        "tracks": {
            "song": {
                "path": str(source),
                "sha256": digest,
                "source_id": "test",
                "instrument_map": str(mapping),
                "instrument_map_revision": 1,
                "targets": [{"stem": "strings", "target_layer_ids": ["strings"]}],
            }
        },
    }
    job = {
        "id": "first",
        "song": "song",
        "input": str(source),
        "input_sha256": digest,
        "model_id": "model",
        "output": str(tmp_path / "first"),
        "targets": ["strings"],
    }
    if separate_jobs:
        plan["local_jobs"] = [
            job,
            {
                **job,
                "id": "second",
                "output": str(tmp_path / "second"),
                "targets": ["bowed_strings"],
            },
        ]
    else:
        plan["local_jobs"] = [{**job, "targets": ["strings", "bowed_strings"]}]
    state = tmp_path / "workflow.json"
    destination = tmp_path / "by-part/song/strings/model.flac"
    if saved:
        state.write_text('{"status": "partial", "jobs": {}}')
        destination.parent.mkdir(parents=True)
        destination.write_bytes(b"preserved FLAC")
    worker = Mock(return_value=Mock(returncode=1))
    api = Mock(side_effect=lambda plan, state: state.update(api_fallback_targets=[]))
    monkeypatch.setattr(orchestrator.subprocess, "run", worker)
    monkeypatch.setattr(orchestrator, "prepare_api_fallback", api)
    model = {
        "id": "model",
        "assets": [],
        "environment": "fake",
        "targets": ["strings", "bowed_strings"],
    }

    with pytest.raises(RuntimeError, match=r"strings/model\.flac.*strings/model\.mp3"):
        orchestrator.run(plan, {"model": model}, max_paid_jobs=1)

    worker.assert_not_called()
    api.assert_not_called()
    if saved:
        assert state.read_text() == '{"status": "partial", "jobs": {}}'
        assert destination.read_bytes() == b"preserved FLAC"
    else:
        assert not state.exists()
