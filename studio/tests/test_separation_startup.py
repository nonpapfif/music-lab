import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
import soundfile as sf

import stem_analysis
from musiccopy import workflow
from stem_separation import bundle, mvsep_batch, runtime, separation_orchestrator


@pytest.fixture
def studio_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    source = Path(__file__).resolve().parents[1]
    studio = tmp_path / "studio"
    for directory in ("musiccopy", "rearrange_studio", "stem_separation"):
        shutil.copytree(source / directory, studio / directory)
    for name in ("studio.py", "run-mvsep.command"):
        shutil.copy2(source / name, studio / name)
    (studio / "config").mkdir()
    monkeypatch.setattr(runtime, "ROOT", studio)
    monkeypatch.setattr(runtime, "PACKAGE", studio / "stem_separation")
    monkeypatch.setenv("MCOPY_ASSETS_ROOT", str(studio))
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("PYTHONPATH", raising=False)
    return studio


def poison(folder: Path, *names: str) -> None:
    for name in names:
        (folder / f"{name}.py").write_text(f"raise RuntimeError('shadowed {name}')\n")


def test_detached_batch_ignores_checkout_dependencies(
    studio_copy: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    batch = tmp_path / "batch"
    batch.mkdir()
    poison(studio_copy, "requests")
    poison(batch, "soundfile")
    state = batch / "state.json"
    state.write_text('{"status": "prepared", "jobs": [{"status": "pending"}]}')
    monkeypatch.setattr(mvsep_batch, "BASE", batch)
    monkeypatch.setattr(mvsep_batch, "STATE", state)
    spawn = subprocess.Popen
    children: list[subprocess.Popen[bytes]] = []

    def start(command: list[str], **kwargs: Any) -> subprocess.Popen[bytes]:
        state.write_text('{"status": "complete", "jobs": []}')
        child = spawn(command, **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(mvsep_batch.subprocess, "Popen", start)
    mvsep_batch.launch(1)
    (child,) = children
    with child:
        assert child.wait(timeout=10) == 0, (batch / "worker.log").read_text()


def test_music_copy_job_ignores_checkout_torch(
    studio_copy: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    poison(studio_copy, "torch")
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    (hooks / "torch.py").write_text(
        "def set_num_threads(count):\n"
        "    assert count == 4\n"
        "    raise RuntimeError('reached the model environment Torch')\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(hooks))
    monkeypatch.setattr(workflow, "ROOT", studio_copy)
    python = studio_copy / "environments/msst/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n')
    python.chmod(0o700)
    model_file = studio_copy / "fake-model"
    model_file.touch()
    model = {
        "id": "bs-roformer-sw-fixed-installed",
        "assets": [],
        "checkpoint": str(model_file),
        "config": str(model_file),
        "targets": ["guitar"],
    }
    (studio_copy / "config/separation-models.json").write_text(json.dumps({"models": [model]}))
    audio = studio_copy / "fake-input.flac"
    audio.touch()
    source = {"sha256": runtime.file_sha256(audio), "file": str(audio)}
    monkeypatch.setattr(workflow, "current_source", lambda *_: source)
    run = tmp_path / "music-copy"
    workflow.separation_stage(run, {"parts": ["guitar"], "local_models": ["guitar-bsroformer"]})
    log = (run / "logs/guitar-bsroformer.log").read_text()
    assert "reached the model environment Torch" in log, log
    assert "shadowed torch" not in log


def test_bootstrap_preserves_arguments_and_relative_imports(
    studio_copy: Path, tmp_path: Path
) -> None:
    (studio_copy / "stem_separation/probe.py").write_text(
        "import json, sys\n"
        "from .runtime import ROOT\n"
        "print(json.dumps([__package__, sys.argv, sys.path, str(ROOT), sys.stdout.write_through]))\n"
    )
    poison(tmp_path, "numpy")
    command = runtime.module_command(sys.executable, "probe", unbuffered=True)
    result = subprocess.check_output(
        [
            sys.executable,
            "-P",
            "-c",
            "import subprocess, sys; subprocess.run(sys.argv[1:], check=True)",
            *command,
            "-c",
            "literal",
        ],
        cwd=tmp_path,
        text=True,
    )
    package, argv, paths, root, write_through = json.loads(result)
    assert package == "stem_separation"
    assert argv == [str(studio_copy / "stem_separation/probe.py"), "-c", "literal"]
    assert str(tmp_path) not in paths and str(studio_copy) not in paths
    assert root == str(studio_copy) and write_through


def test_explicit_timeline_assets_root_reaches_the_worker(
    studio_copy: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (studio_copy / "stem_separation/probe.py").write_text(
        "from .runtime import assets_root\nprint(assets_root())\n"
    )
    assets = tmp_path / "override"
    monkeypatch.setattr(stem_analysis, "inspect_timeline", lambda _: {})

    def separate(*args: object) -> None:
        result = subprocess.check_output(
            runtime.module_command(sys.executable, "probe", isolated=True),
            cwd=studio_copy,
            text=True,
        )
        assert result.strip() == str(assets)

    monkeypatch.setattr(bundle, "separate_bundle", separate)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "stem_analysis",
            "separate",
            "manifest.json",
            "output",
            "--model",
            "fake",
            "--targets",
            "guitar",
            "--assets-root",
            str(assets),
        ],
    )
    stem_analysis.main()


@pytest.mark.parametrize("user_pythonpath", [False, True])
def test_studio_separation_passes_original_pythonpath_to_model(
    studio_copy: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, user_pythonpath: bool
) -> None:
    poison(studio_copy, "numpy")
    monkeypatch.setenv("MCOPY_PYTHON", sys.executable)
    user_path = tmp_path / "user"
    user_path.mkdir()
    if user_pythonpath:
        monkeypatch.setenv("PYTHONPATH", str(user_path))
    trace = tmp_path / "model-environment"
    python = studio_copy / "environments/fake/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text(
        "#!/bin/sh\n"
        'printf "%s\\n" "${PYTHONPATH-unset}" "$PWD" "$1" "$2" > '
        f"{shlex.quote(str(trace))}\n"
    )
    python.chmod(0o700)
    source = tmp_path / "input"
    source.touch()
    registry = tmp_path / "registry.json"
    registry.write_text('{"models": [{"id": "fake", "environment": "fake", "assets": []}]}')
    work = tmp_path / "runs"
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            {
                "execution_order": "local_first",
                "registry": str(registry),
                "work_dir": str(work),
                "tracks": {},
                "local_jobs": [{"input": str(source), "model_id": "fake", "targets": ["guitar"]}],
            }
        )
    )
    subprocess.run(
        [sys.executable, "-m", "studio", "separation", "validate", "--plan", str(plan)],
        cwd=studio_copy,
        capture_output=True,
        check=True,
        timeout=10,
    )
    assert trace.read_text().splitlines() == [
        str(user_path) if user_pythonpath else "unset",
        str(studio_copy),
        "-I",
        "-u",
    ]
    assert json.loads((work / "model-validation.json").read_text())["status"] == "complete"


def test_shell_starts_a_detached_plan_without_checkout_imports(
    studio_copy: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    poison(studio_copy, "numpy")
    (tmp_path / "dirname").symlink_to("/usr/bin/dirname")
    monkeypatch.setenv("MCOPY_PYTHON", sys.executable)
    source = tmp_path / "input"
    source.touch()
    registry = tmp_path / "registry.json"
    registry.write_text('{"models": []}')
    mapping = tmp_path / "instrument-map.json"
    mapping.write_text(
        '{"revision": 1, "source_id": "fixture", "layers": [{"layer_id": "g", "presence": "confirmed"}]}'
    )
    target = {"stem": "guitar", "target_layer_ids": ["g"]}
    fallback = tmp_path / "fallback.json"
    fallback.write_text('{"jobs": [{"song": "song", "stem": "guitar"}], "tracks": {"song": {}}}')
    work = tmp_path / "runs"
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            {
                "execution_order": "local_first",
                "registry": str(registry),
                "work_dir": str(work),
                "local_jobs": [],
                "tracks": {
                    "song": {
                        "path": str(source),
                        "sha256": runtime.file_sha256(source),
                        "source_id": "fixture",
                        "instrument_map": str(mapping),
                        "instrument_map_revision": 1,
                        "targets": [target],
                    }
                },
                "api_plan": str(tmp_path / "generated-api.json"),
                "api_work_dir": str(tmp_path / "api"),
                "api_fallback_plan": str(fallback),
            }
        )
    )
    completed = subprocess.run(
        [studio_copy / "run-mvsep.command", "--plan", plan],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    assert json.loads(completed.stdout)["log"] == str(work / "orchestrator.log")
    state = work / "workflow.json"
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if state.is_file() and json.loads(state.read_text()).get("completed_at"):
            break
        time.sleep(0.02)
    assert state.is_file(), (work / "orchestrator.log").read_text()
    assert json.loads(state.read_text())["api_status"] == "budget_blocked"


def test_ensure_api_starts_prepare_and_launch_without_checkout_imports(
    studio_copy: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    poison(studio_copy, "requests")
    poison(tmp_path, "soundfile")
    monkeypatch.chdir(tmp_path)
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    (hooks / "sitecustomize.py").write_text(
        "import os, requests\n"
        "def stop():\n"
        "    print(os.getcwd(), os.environ['PYTHONPATH'], flush=True)\n"
        "    raise RuntimeError('test stopped before contacting API')\n"
        "requests.Session = stop\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(hooks))
    monkeypatch.setenv("MVSEP_API_TOKEN", "synthetic")
    source = tmp_path / "input.flac"
    sf.write(source, [[0.1, 0.1]] * 100, 44100)
    template = tmp_path / "api-plan.json"
    template.write_text(
        json.dumps(
            {
                "tracks": {"song": {"path": str(source)}},
                "jobs": [
                    {
                        "song": "song",
                        "stem": "guitar",
                        "settings": {"sep_type": 31, "output_format": 2, "is_demo": 0},
                    }
                ],
            }
        )
    )
    batch = tmp_path / "batch"
    assert separation_orchestrator.ensure_api(
        {"api_plan": str(template), "api_work_dir": str(batch)}, 1
    )
    state = json.loads((batch / "state.json").read_text())
    assert state["status"] == "stopped" and state["error"] == "test stopped before contacting API"
    assert f"{batch} {hooks}" in (batch / "worker.log").read_text()
    assert os.environ["PYTHONPATH"] == str(hooks)
