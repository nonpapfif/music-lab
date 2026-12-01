import json
import os
import shutil
import subprocess
import sys
import venv
from pathlib import Path
from unittest.mock import Mock

import imageio_ffmpeg
import pytest

from stem_separation import runtime
from stem_separation import separation_model_worker as worker
from stem_separation.runtime import module_command


@pytest.mark.parametrize(
    "initial",
    ["dangling", "working-link", "regular-file", "missing", "bare", "not-found", "self", "alias"],
)
def test_worker_repairs_only_missing_ffmpeg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, initial: str
) -> None:
    binary, bundled, external = (tmp_path / name for name in ("ffmpeg", "bundled", "external"))
    bundled.touch()
    bundled.chmod(0o755)
    tools = tmp_path / "tools"
    tools.mkdir()
    command = str(bundled)
    if initial in {"bare", "not-found"}:
        command = "ffmpeg"
        if initial == "bare":
            (tools / command).symlink_to(bundled)
    elif initial == "self":
        command = str(binary)
    elif initial == "alias":
        (tools / "ffmpeg").symlink_to(binary)
        command = str(tools / "ffmpeg")
    if initial == "regular-file":
        binary.write_text("existing executable")
    elif initial != "missing":
        if initial == "working-link":
            external.touch()
        binary.symlink_to(external)
    source = tmp_path / "input.wav"
    source.write_bytes(b"fake input")
    job = tmp_path / "job.json"
    model = {"id": "fake-model"}
    identity = worker.model_sha256(model)
    job.write_text(
        json.dumps(
            {
                "input": str(source),
                "output": str(tmp_path / "output"),
                "model": model,
                "model_sha256": identity,
            }
        )
    )
    monkeypatch.setattr(sys, "argv", ["separation_model_worker", "--job", str(job)])
    monkeypatch.setattr(sys, "executable", str(tmp_path / "python"))
    monkeypatch.setenv("PATH", os.pathsep.join(map(str, (tmp_path, tools))))
    monkeypatch.setattr(worker.importlib.util, "find_spec", lambda _: None)
    monkeypatch.setattr(imageio_ffmpeg, "get_ffmpeg_exe", lambda: command)
    load, separate = Mock(return_value=(None, None)), Mock()
    monkeypatch.setattr(worker, "load_model", load)
    monkeypatch.setattr(worker, "separate", separate)

    if initial in {"not-found", "self", "alias"}:
        with pytest.raises(RuntimeError, match="usable ffmpeg executable"):
            worker.main()
        assert binary.readlink() == external
        assert not (tmp_path / "output").exists()
        load.assert_not_called()
        separate.assert_not_called()
        return

    worker.main()

    if initial == "regular-file":
        assert not binary.is_symlink()
        assert binary.read_text() == "existing executable"
    else:
        expected = {"working-link": external, "bare": tools / "ffmpeg"}.get(initial, bundled)
        assert binary.readlink() == expected
    assert (
        json.loads((tmp_path / "output/raw-manifest.json").read_text())["model_sha256"] == identity
    )
    load.assert_called_once_with(model)
    separate.assert_called_once_with(json.loads(job.read_text()), None, None)


def test_plan_model_worker_loads_its_own_torch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    studio = tmp_path / "studio"
    package = studio / "stem_separation"
    shutil.copytree(runtime.PACKAGE, package)
    monkeypatch.setattr(runtime, "PACKAGE", package)
    (studio / "yaml.py").write_text("raise RuntimeError('checkout YAML was imported')\n")
    environment = tmp_path / "msst"
    venv.create(environment)
    python = environment / "bin/python"
    packages = Path(
        subprocess.check_output(
            [python, "-I", "-c", "import site; print(site.getsitepackages()[0])"],
            text=True,
        ).strip()
    )
    (python.parent / "ffmpeg").touch()
    (packages / "imageio_ffmpeg.py").touch()
    (packages / "yaml.py").write_text("def full_load(text): return {}\n")
    (packages / "torch.py").write_text(
        "def set_num_threads(count): assert count == 4\n"
        "def manual_seed(seed): assert seed == 0\n"
        "def load(path, **kwargs): return 10\n"
    )
    overrides = tmp_path / "overrides"
    overrides.mkdir()
    (overrides / "torch.py").write_text(
        (packages / "torch.py").read_text().replace("return 10", "return 20")
    )
    utils = tmp_path / "vendor/msst/utils"
    utils.mkdir(parents=True)
    (utils / "__init__.py").touch()
    (utils / "settings.py").write_text(
        "class Network:\n"
        "    def eval(self): return self\n"
        "def get_model_from_config(name, path): return Network(), None\n"
        "def parse_args_inference(options): return None\n"
    )
    (utils / "model_utils.py").write_text(
        "def load_start_checkpoint(args, network, checkpoint, **kwargs):\n    print(checkpoint)\n"
    )
    source = tmp_path / "source.wav"
    source.touch()
    job = tmp_path / "job.json"
    job.write_text(
        json.dumps(
            {
                "input": str(source),
                "output": str(tmp_path / "output"),
                "model": {
                    "runner": "msst",
                    "model_type": "fake",
                    "id": "fake",
                    "config": str(source),
                    "checkpoint": str(source),
                },
            }
        )
    )
    result = subprocess.run(
        [
            *module_command(python, "separation_model_worker", isolated=True, unbuffered=True),
            "--job",
            str(job),
            "--validate",
        ],
        cwd=studio,
        env={"MCOPY_ASSETS_ROOT": str(tmp_path), "PYTHONPATH": str(overrides)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.splitlines()[0] == "10"
    assert json.loads((tmp_path / "output/validation.json").read_text())["status"] == "model_loaded"
