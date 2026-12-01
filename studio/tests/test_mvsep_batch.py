import fcntl
import json
import os
import signal
import subprocess
import sys
from contextlib import suppress
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from stem_separation import mvsep_batch, separation_orchestrator
from stem_separation.runtime import ROOT


@pytest.mark.parametrize("closed_fd", [0, 2])
def test_cli_launch_with_a_closed_standard_descriptor(tmp_path: Path, closed_fd: int) -> None:
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    tmp_path = tmp_path / "batch"
    tmp_path.mkdir()
    state = tmp_path / "state.json"
    state.write_text('{"status": "prepared", "jobs": [{"status": "pending"}]}')
    (tmp_path / "requests.py").write_text("raise AssertionError('loaded from the batch folder')")
    (hooks / "sitecustomize.py").write_text(
        """
import json
import os
import subprocess
import sys
from pathlib import Path

base = Path(os.environ["TEST_BATCH_DIR"])
state = base / "state.json"
if sys.argv[1:2] == ["launch"] and not os.environ.get("TEST_DUPLICATE"):
    popen = subprocess.Popen

    def spawn(command, **kwargs):
        state.write_text('{"status": "complete", "jobs": []}')
        # Keep the real worker in the test-owned session for outer timeout cleanup.
        kwargs["start_new_session"] = False
        worker = popen(command, **kwargs)
        try:
            env = {**os.environ, "TEST_DUPLICATE": "1"}
            with popen(
                [sys.executable, "-m", "stem_separation.mvsep_batch", "launch",
                 "--work-dir", str(base)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
            ) as duplicate:
                try:
                    stdout, _ = duplicate.communicate(timeout=10)
                except subprocess.TimeoutExpired:
                    duplicate.kill()
                    duplicate.communicate()
                    raise RuntimeError("Duplicate launch timed out") from None
            (base / "duplicate.json").write_text(json.dumps([duplicate.returncode, json.loads(stdout)]))
            try:
                (base / "worker-exit").write_text(str(worker.wait(timeout=10)))
            except subprocess.TimeoutExpired:
                raise RuntimeError("MVSep worker timed out") from None
        finally:
            if worker.poll() is None:
                worker.kill()
            worker.wait()
        return worker

    subprocess.Popen = spawn
elif sys.argv[1:2] == ["run"]:
    read_text = Path.read_text

    def record_read(path, *args, **kwargs):
        result = read_text(path, *args, **kwargs)
        if path == state:
            (base / "worker-state").write_text(result)
        return result

    Path.read_text = record_read
"""
    )
    bootstrap = """
import os
import sys

for fd in sys.argv[1].split(","):
    os.close(int(fd))
os.execv(sys.executable, [sys.executable, "-u", "-m", "stem_separation.mvsep_batch", *sys.argv[2:]])
"""
    with subprocess.Popen(
        [
            sys.executable,
            "-c",
            bootstrap,
            str(closed_fd),
            "launch",
            "--work-dir",
            str(tmp_path),
            "--max-paid-jobs",
            "1",
            "--key-file",
            str(tmp_path / "unused-key"),
        ],
        env={
            "PYTHONPATH": os.pathsep.join([str(hooks), str(ROOT)]),
            "PATH": str(tmp_path),
            "TEST_BATCH_DIR": str(tmp_path),
        },
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as launcher:
        try:
            stdout, stderr = launcher.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(launcher.pid, signal.SIGKILL)
            launcher.communicate()
            pytest.fail("MVSep launcher timed out", pytrace=False)
    assert launcher.returncode == 0, (stdout, stderr)
    assert json.loads(stdout)["event"] == "launched"
    assert (tmp_path / "worker-exit").read_text() == "0", (tmp_path / "worker.log").read_text()
    assert json.loads((tmp_path / "worker-state").read_text()) == {"status": "complete", "jobs": []}
    code, duplicate = json.loads((tmp_path / "duplicate.json").read_text())
    assert code == 0 and duplicate["event"] == "already_running"
    with (tmp_path / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_launch_reserves_the_worker_lock_across_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    state = tmp_path / "state.json"
    state.write_text('{"status": "prepared", "jobs": [{"status": "pending"}]}')
    monkeypatch.setattr(mvsep_batch, "BASE", tmp_path)
    monkeypatch.setattr(mvsep_batch, "STATE", state)
    monkeypatch.setattr(mvsep_batch, "engine_environment", dict)
    monkeypatch.setattr(mvsep_batch, "keep_awake_until_exit", Mock())
    token, submit = Mock(), Mock()
    monkeypatch.setattr(mvsep_batch, "read_token", token)
    monkeypatch.setattr(mvsep_batch, "submit", submit)
    children: list[int] = []
    held: list[int] = []

    def spawn(command: list[str], **kwargs: Any) -> Mock:
        assert command[-1] == "1"
        children.append(100 + len(children))
        if len(children) == 1:
            mvsep_batch.launch(1)
        for fd in kwargs.get("pass_fds", ()):
            held.append(os.dup(fd))
        return Mock(pid=children[-1])

    monkeypatch.setattr(mvsep_batch.subprocess, "Popen", spawn)
    try:
        mvsep_batch.launch(1)
        mvsep_batch.launch(1)
        assert children == [100]
        assert (tmp_path / "worker.pid").read_text() == "100\n"
        assert capsys.readouterr().out.count("already running") == 2
        assert state.read_text() == '{"status": "prepared", "jobs": [{"status": "pending"}]}'
        token.assert_not_called()
        submit.assert_not_called()
    finally:
        for fd in held:
            os.close(fd)


def test_ensure_api_waits_for_the_existing_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = tmp_path / "state.json"
    saved = {"status": "prepared", "jobs": [{"status": "pending"}]}
    state.write_text(json.dumps(saved))
    monkeypatch.setattr(mvsep_batch, "BASE", tmp_path)
    monkeypatch.setattr(mvsep_batch, "STATE", state)
    monkeypatch.setattr(mvsep_batch, "engine_environment", dict)
    monkeypatch.setattr(mvsep_batch, "keep_awake_until_exit", Mock())
    spawn = Mock(return_value=Mock(pid=20))
    monkeypatch.setattr(mvsep_batch.subprocess, "Popen", spawn)
    batch_env = {"PYTHONPATH": str(ROOT)}
    monkeypatch.setattr(separation_orchestrator, "engine_environment", lambda: batch_env)
    launch = Mock(side_effect=lambda *args, **kwargs: mvsep_batch.launch(1))
    monkeypatch.setattr(separation_orchestrator.subprocess, "run", launch)
    monkeypatch.setattr(
        separation_orchestrator.time,
        "sleep",
        lambda _: state.write_text(json.dumps({**saved, "status": "running", "updated_at": "new"})),
    )

    with (tmp_path / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert separation_orchestrator.ensure_api({"api_work_dir": str(tmp_path)}, 1)
    spawn.assert_not_called()
    launch.assert_called_once()
    assert launch.call_args.kwargs == {"check": True, "env": batch_env}
    assert launch.call_args.args[0][-4:] == ["--work-dir", str(tmp_path), "--max-paid-jobs", "1"]


@pytest.mark.parametrize(
    ("first_outputs", "second_stem", "second_outputs", "residuals", "collision"),
    [
        (["guitar", "bass"], "bass", None, False, r"song/bass\.flac"),
        (["guitar", "lead"], "bass", ["bass", "lead"], True, r"song/lead\.flac"),
        (None, "guitar_alt", None, True, r"song/removed/guitar_alt_"),
        (None, "guitar_alt", None, False, None),
        (None, "guitar_alt", ["guitar_alt"], True, None),
        (None, "guitar_-alt", None, True, None),
    ],
)
def test_prepare_checks_download_destinations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    first_outputs: list[str] | None,
    second_stem: str,
    second_outputs: list[str] | None,
    residuals: bool,
    collision: str | None,
) -> None:
    base = tmp_path / "batch"
    source = tmp_path / "input.flac"
    sf.write(source, np.full((32, 2), 0.25), 44100, subtype="PCM_16")
    plan = tmp_path / "plan.json"
    settings = {"sep_type": 31, "output_format": 2, "is_demo": 0}
    jobs = [
        {
            "song": "song",
            "stem": stem,
            "settings": settings,
            **({} if selected is None else {"selected_outputs": selected}),
        }
        for stem, selected in [("guitar", first_outputs), (second_stem, second_outputs)]
    ]
    plan.write_text(
        json.dumps(
            {
                "tracks": {"song": {"path": str(source)}},
                "jobs": jobs,
                "download_residuals": residuals,
            }
        )
    )
    state = base / "state.json"
    monkeypatch.setattr(mvsep_batch, "BASE", base)
    monkeypatch.setattr(mvsep_batch, "PLAN_FILE", plan)
    monkeypatch.setattr(mvsep_batch, "STATE", state)
    token, submit = Mock(), Mock()
    monkeypatch.setattr(mvsep_batch, "read_token", token)
    monkeypatch.setattr(mvsep_batch, "submit", submit)

    if collision is not None:
        with pytest.raises(RuntimeError, match=collision):
            mvsep_batch.prepare()
        assert not state.exists()
    else:
        mvsep_batch.prepare()
        assert len(json.loads(state.read_text())["jobs"]) == 2
    token.assert_not_called()
    submit.assert_not_called()


@pytest.mark.parametrize(
    ("layout", "stems", "residuals", "collision"),
    [
        ("case", ("bass", "bass"), False, "output collision"),
        ("case", ("bass", "drums"), False, None),
        ("case", ("guitar", "guitar_lead"), True, "residual output collision"),
        ("unicode-links", ("bass", "bass"), False, "output collision"),
        ("unicode-links", ("guitar", "guitar_lead"), True, "residual output collision"),
        ("removed-links", ("guitar", "guitar_lead"), True, "residual output collision"),
        ("removed-links", ("guitar", "guitar"), True, "residual output collision"),
        ("primary-link", ("guitar", "guitar_other"), True, "residual output collision"),
        ("unicode-links", ("guitar", "bass"), True, None),
    ],
)
def test_prepare_compares_portable_song_and_removed_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    layout: str,
    stems: tuple[str, str],
    residuals: bool,
    collision: str | None,
) -> None:
    base = tmp_path / "batch"
    base.mkdir()
    source = tmp_path / "input.flac"
    sf.write(source, np.full((32, 2), 0.25), 44100)
    first, second = ("Song", "song") if layout == "case" else ("First", "Second")
    if layout == "unicode-links":
        for song, name in [(first, "caf\u00e9"), (second, "cafe\u0301")]:
            target = tmp_path / name
            target.mkdir(exist_ok=True)
            (base / song).symlink_to(target, target_is_directory=True)
    elif layout in {"removed-links", "primary-link"}:
        for song in (first, second):
            (base / song).mkdir()
        target = tmp_path / "removed" if layout == "removed-links" else base / second
        target.mkdir(exist_ok=True)
        (base / first / "removed").symlink_to(target, target_is_directory=True)
        if layout == "removed-links":
            (base / second / "removed").symlink_to(target, target_is_directory=True)
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            {
                "tracks": {song: {"path": str(source)} for song in (first, second)},
                "jobs": [
                    {
                        "song": song,
                        "stem": stem,
                        "settings": {"sep_type": 31, "output_format": 2, "is_demo": 0},
                    }
                    for song, stem in zip((first, second), stems, strict=True)
                ],
                "download_residuals": residuals,
            }
        )
    )
    state = base / "state.json"
    monkeypatch.setattr(mvsep_batch, "BASE", base)
    monkeypatch.setattr(mvsep_batch, "STATE", state)
    monkeypatch.setattr(mvsep_batch, "PLAN_FILE", plan)

    if collision is None:
        mvsep_batch.prepare()
        assert len(json.loads(state.read_text())["jobs"]) == 2
    else:
        with pytest.raises(RuntimeError, match=collision):
            mvsep_batch.prepare()
        assert not state.exists()


@pytest.mark.parametrize("descriptor", [0, 1, 2, "wrong"])
def test_invalid_inherited_lock_is_never_wrapped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, descriptor: int | str
) -> None:
    (tmp_path / "worker.lock").touch()
    monkeypatch.setattr(mvsep_batch, "BASE", tmp_path)
    wrap = Mock(side_effect=AssertionError("fdopen must not be called"))
    monkeypatch.setattr(mvsep_batch.os, "fdopen", wrap)
    with (tmp_path / "unrelated").open("a") as other:
        with pytest.raises(RuntimeError, match="descriptor"):
            mvsep_batch.run(
                inherited_lock=descriptor if isinstance(descriptor, int) else other.fileno()
            )
        assert os.path.samestat(os.fstat(other.fileno()), (tmp_path / "unrelated").stat())
    wrap.assert_not_called()


def test_correct_inherited_descriptor_still_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = tmp_path / "state.json"
    state.write_text('{"status": "complete", "jobs": []}')
    monkeypatch.setattr(mvsep_batch, "BASE", tmp_path)
    monkeypatch.setattr(mvsep_batch, "STATE", state)
    with (tmp_path / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        mvsep_batch.run(inherited_lock=os.dup(lock.fileno()))
        with (tmp_path / "worker.lock").open("a") as contender, pytest.raises(BlockingIOError):
            fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert state.read_text() == '{"status": "complete", "jobs": []}'
