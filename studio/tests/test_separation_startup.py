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

HOSTILE_PATHS = ("trailing", "dot", "absolute")


@pytest.fixture
def studio_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    source = Path(__file__).resolve().parents[1]
    studio = tmp_path / "studio"
    for directory in ("musiccopy", "rearrange_studio", "stem_separation"):
        shutil.copytree(source / directory, studio / directory)
    shutil.copy2(source / "studio.py", studio / "studio.py")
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


@pytest.fixture(params=HOSTILE_PATHS)
def hostile_pythonpath(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> str | None:
    if request.param is None:
        monkeypatch.delenv("PYTHONPATH", raising=False)
        return None
    shadow = tmp_path / "shadow"
    shadow.mkdir()
    poison(shadow, "requests", "torch", "numpy", "yaml", "soundfile")
    values = {"trailing": f"{tmp_path / 'empty'}{os.pathsep}", "dot": ".", "absolute": str(shadow)}
    value = values[request.param]
    monkeypatch.setenv("PYTHONPATH", value)
    return value


def test_detached_batch_ignores_checkout_dependencies(
    studio_copy: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    child_runtime: tuple[Path, Path],
    hostile_pythonpath: str,
) -> None:
    python, packages = child_runtime
    batch = tmp_path / "batch"
    batch.mkdir()
    poison(studio_copy, "requests")
    poison(batch, "soundfile")
    trace = batch / "pythonpath"
    (packages / "sitecustomize.py").write_text(
        f"import os\nfrom pathlib import Path\nPath({str(trace)!r}).write_text(os.environ['PYTHONPATH'])\n"
    )
    monkeypatch.setattr(sys, "executable", str(python))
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
    assert trace.read_text() == hostile_pythonpath


def test_music_copy_job_ignores_checkout_torch(
    studio_copy: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    child_runtime: tuple[Path, Path],
    hostile_pythonpath: str,
) -> None:
    poison(studio_copy, "torch")
    python, packages = child_runtime
    (packages / "torch.py").write_text(
        "import os\n"
        "def set_num_threads(count):\n"
        "    assert count == 4\n"
        "    print('PYTHONPATH=' + os.environ['PYTHONPATH'], flush=True)\n"
        "    raise RuntimeError('reached the model environment Torch')\n"
    )
    monkeypatch.setattr(workflow, "ROOT", studio_copy)
    (studio_copy / "environments").mkdir()
    (studio_copy / "environments/msst").symlink_to(python.parent.parent)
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
    assert f"PYTHONPATH={hostile_pythonpath}\n" in log


def test_bootstrap_preserves_arguments_and_relative_imports(
    studio_copy: Path, tmp_path: Path, child_runtime: tuple[Path, Path]
) -> None:
    python, _ = child_runtime
    (studio_copy / "stem_separation/probe.py").write_text(
        "import json, sys\n"
        "from .runtime import ROOT\n"
        "print(json.dumps([__package__, sys.argv, sys.path, str(ROOT), "
        "sys.stdout.write_through, sys.pycache_prefix]))\n"
    )
    poison(tmp_path, "numpy")
    command = runtime.module_command(python, "probe", unbuffered=True)
    result = subprocess.check_output(
        [
            python,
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
    package, argv, paths, root, write_through, cache = json.loads(result)
    assert package == "stem_separation"
    assert argv == [str(studio_copy / "stem_separation/probe.py"), "-c", "literal"]
    assert str(tmp_path) not in paths and str(studio_copy) not in paths
    assert root == str(studio_copy) and write_through
    assert cache == str(tmp_path / "pycache")


def test_explicit_timeline_assets_root_reaches_the_worker(
    studio_copy: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    child_runtime: tuple[Path, Path],
) -> None:
    python, _ = child_runtime
    (studio_copy / "stem_separation/probe.py").write_text(
        "from .runtime import assets_root\nprint(assets_root())\n"
    )
    assets = tmp_path / "override"
    monkeypatch.setattr(stem_analysis, "inspect_timeline", lambda _: {})

    def separate(*args: object) -> None:
        result = subprocess.check_output(
            runtime.module_command(python, "probe"),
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


@pytest.mark.parametrize(
    "hostile_pythonpath", (*HOSTILE_PATHS, pytest.param(None, id="unset")), indirect=True
)
def test_studio_separation_passes_original_pythonpath_to_model(
    studio_copy: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    child_runtime: tuple[Path, Path],
    hostile_pythonpath: str | None,
) -> None:
    poison(studio_copy, "numpy")
    interpreter, _ = child_runtime
    monkeypatch.setenv("MCOPY_PYTHON", str(interpreter))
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
        [interpreter, "-m", "studio", "separation", "validate", "--plan", str(plan)],
        cwd=studio_copy,
        capture_output=True,
        check=True,
        timeout=10,
    )
    assert trace.read_text().splitlines() == [
        "unset" if hostile_pythonpath is None else hostile_pythonpath,
        str(studio_copy),
        "-I",
        "-u",
    ]
    assert json.loads((work / "model-validation.json").read_text())["status"] == "complete"


def test_studio_starts_a_detached_plan_without_checkout_imports(
    studio_copy: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    child_runtime: tuple[Path, Path],
    hostile_pythonpath: str,
) -> None:
    poison(studio_copy, "numpy")
    python, packages = child_runtime
    monkeypatch.setenv("MCOPY_PYTHON", str(python))
    trace = tmp_path / "detached-pythonpath"
    (packages / "sitecustomize.py").write_text(
        "import os, sys\n"
        "from pathlib import Path\n"
        "if 'run' in sys.argv[1:]:\n"
        f"    Path({str(trace)!r}).write_text(os.environ['PYTHONPATH'])\n"
    )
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
        [python, "-m", "studio", "separation", "launch", "--plan", plan],
        cwd=studio_copy,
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
    assert trace.read_text() == hostile_pythonpath


def test_ensure_api_starts_prepare_and_launch_without_checkout_imports(
    studio_copy: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    child_runtime: tuple[Path, Path],
    hostile_pythonpath: str,
) -> None:
    poison(studio_copy, "requests")
    poison(tmp_path, "soundfile")
    monkeypatch.chdir(tmp_path)
    python, packages = child_runtime
    monkeypatch.setattr(sys, "executable", str(python))
    trace = tmp_path / "api-pythonpath"
    (packages / "sitecustomize.py").write_text(
        "import json, os, requests, sys\n"
        f"with open({str(trace)!r}, 'a') as stream:\n"
        "    action = next(arg for arg in sys.argv if arg in {'prepare', 'launch', 'run'})\n"
        "    print(json.dumps([action, os.environ['PYTHONPATH']]), file=stream)\n"
        "def stop():\n"
        "    print(os.getcwd(), os.environ['PYTHONPATH'], flush=True)\n"
        "    raise RuntimeError('test stopped before contacting API')\n"
        "requests.Session = stop\n"
    )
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
    assert f"{batch} {hostile_pythonpath}" in (batch / "worker.log").read_text()
    assert [json.loads(line) for line in trace.read_text().splitlines()] == [
        [action, hostile_pythonpath] for action in ("prepare", "launch", "run")
    ]
    assert os.environ["PYTHONPATH"] == hostile_pythonpath


@pytest.mark.parametrize("action", ["copy", "separation"])
def test_studio_delegates_without_importing_arrangement(
    studio_copy: Path,
    monkeypatch: pytest.MonkeyPatch,
    child_runtime: tuple[Path, Path],
    action: str,
) -> None:
    python, _ = child_runtime
    monkeypatch.setenv("MCOPY_PYTHON", str(python))
    poison(studio_copy / "rearrange_studio", "service", "workflow")
    (studio_copy / "music_copy.py").write_text("print('delegated to Music Copy')\n")
    result = subprocess.check_output(
        [python, "-m", "studio", action, "--help"],
        cwd=studio_copy,
        text=True,
    )
    assert (
        "delegated to Music Copy" if action == "copy" else "separation_orchestrator.py"
    ) in result


def test_keep_awake_ends_with_the_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    spawn = Mock()
    monkeypatch.setattr(runtime.shutil, "which", Mock(return_value="caffeinate"))
    monkeypatch.setattr(runtime.subprocess, "Popen", spawn)
    runtime.keep_awake_until_exit(123)
    spawn.assert_called_once_with(
        ["caffeinate", "-i", "-w", "123"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
