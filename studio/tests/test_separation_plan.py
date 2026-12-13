import errno
import fcntl
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any, BinaryIO, TextIO
from unittest.mock import Mock

import pytest

from stem_separation import registry, runtime
from stem_separation import separation_orchestrator as orchestrator
from stem_separation.demucs import torch_home
from stem_separation.separation_model_worker import file_sha256


def test_asset_root_retains_music_copy_path_semantics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MCOPY_ASSETS_ROOT", raising=False)
    monkeypatch.delenv("TORCH_HOME", raising=False)
    monkeypatch.setenv("STEM_ANALYSIS_ASSETS_ROOT", str(tmp_path))
    assert runtime.assets_root() == runtime.ROOT
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MCOPY_ASSETS_ROOT", "")
    assert runtime.assets_root() == tmp_path
    assert torch_home() == tmp_path / "models/torch"
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "cache"))
    assert torch_home() == tmp_path / "cache"
    monkeypatch.setenv("MCOPY_ASSETS_ROOT", "relative")
    assert runtime.assets_root() == tmp_path / "relative"
    monkeypatch.setenv("MCOPY_ASSETS_ROOT", "~/assets")
    assert runtime.assets_root() == Path.home() / "assets"


def test_registry_custom_default_and_legacy_packaged_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    default = tmp_path / "separation-models.json"
    packaged = tmp_path / "packaged.json"
    legacy = tmp_path / "projects/stem-analysis/stem_separation/config/separation-models.json"
    monkeypatch.setattr(registry, "DEFAULT_REGISTRY", default)
    monkeypatch.setattr(registry, "PACKAGED_REGISTRY", packaged)
    packaged.write_text('{"models": [{"id": "packaged"}]}')
    assert registry.read_models(default) == [{"id": "packaged"}]
    default.write_text('{"models": [{"id": "custom"}]}')
    assert registry.read_models(default) == [{"id": "custom"}]
    assert registry.read_models(legacy) == [{"id": "packaged"}]
    legacy.parent.mkdir(parents=True)
    legacy.write_text('{"models": [{"id": "legacy-absolute"}]}')
    assert registry.read_models(legacy) == [{"id": "legacy-absolute"}]


@pytest.mark.parametrize("action", ["run", "validate", "launch"])
def test_bundled_plan_has_no_extraction_jobs(
    action: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(orchestrator, "ROOT", tmp_path)
    plan = orchestrator.load_plan(orchestrator.DEFAULT_PLAN)
    assert plan["tracks"] == {}
    assert plan["local_jobs"] == []
    assert plan["reused_outputs"] == []
    monkeypatch.setattr(sys, "argv", ["separation_orchestrator", action])

    with pytest.raises(SystemExit, match="No extraction jobs are configured"):
        orchestrator.main()

    assert not Path(plan["work_dir"]).exists()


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


def test_worker_waits_for_an_in_progress_status_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock_path = tmp_path / "workflow.lock"
    lock_path.touch()
    probed, contended = Event(), Event()
    flock = fcntl.flock

    def observe(file: BinaryIO | TextIO, operation: int) -> None:
        try:
            flock(file, operation)
        except BlockingIOError:
            contended.set()
            raise
        if operation == fcntl.LOCK_SH | fcntl.LOCK_NB:
            probed.set()
            assert contended.wait(5)

    monkeypatch.setattr(orchestrator.fcntl, "flock", observe)
    with ThreadPoolExecutor(max_workers=1) as pool:
        status = pool.submit(orchestrator.workflow_worker_alive, lock_path)
        assert probed.wait(5)
        orchestrator.run({"work_dir": str(tmp_path), "local_jobs": []}, {})
        assert status.result(timeout=5) is False

    assert json.loads((tmp_path / "workflow.json").read_text())["status"] == "complete"


@pytest.mark.parametrize("validate", [False, True])
def test_worker_exits_with_the_old_error_when_the_lock_stays_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, validate: bool
) -> None:
    elapsed = 0.0

    def advance(seconds: float) -> None:
        nonlocal elapsed
        assert 0 < seconds <= 0.1
        elapsed += seconds

    monkeypatch.setattr(
        orchestrator, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=advance)
    )
    name = "model-validation" if validate else "workflow"
    lock_path = tmp_path / f"{name}.lock"
    state_path = tmp_path / f"{name}.json"
    state = b'{"status": "running", "jobs": {}}'
    state_path.write_bytes(state)

    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError) as error:
            orchestrator.run({"work_dir": str(tmp_path), "local_jobs": []}, {}, validate=validate)

    assert error.value.errno == errno.EAGAIN
    assert elapsed == pytest.approx(0 if validate else 1)
    assert state_path.read_bytes() == state
    assert sorted(tmp_path.iterdir()) == [state_path, lock_path]


@pytest.mark.parametrize(
    ("songs", "stems", "linked", "collision"),
    [
        (("Song", "song"), ("bass", "bass"), False, True),
        (("Caf\u00e9", "CAFE\u0301"), ("vocal", "vocals"), False, True),
        (("song", "song"), ("caf\u00e9", "cafe\u0301"), True, True),
        (("first", "second"), ("Bass", "bass"), True, True),
        (("first", "second"), ("bass", "drums"), True, False),
    ],
)
def test_local_claims_compare_portable_paths(
    tmp_path: Path, songs: tuple[str, str], stems: tuple[str, str], linked: bool, collision: bool
) -> None:
    actual, alternate = tmp_path / "first", tmp_path / "second"
    if linked:
        actual.mkdir()
        alternate.symlink_to(actual, target_is_directory=True)
    jobs = [
        {"song": song, "model_id": "model", "output": str(output), "targets": [stem]}
        for song, stem, output in zip(songs, stems, (actual, alternate), strict=True)
    ]
    plan = {"work_dir": str(tmp_path), "local_jobs": jobs}
    if collision:
        with pytest.raises(RuntimeError, match="Local output collision"):
            orchestrator.check_local_output_paths(plan)
    else:
        orchestrator.check_local_output_paths(plan)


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
