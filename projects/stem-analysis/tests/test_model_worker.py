import json
import sys
from pathlib import Path
from unittest.mock import Mock

import imageio_ffmpeg
import pytest

from stem_separation import separation_model_worker as worker


@pytest.mark.parametrize("initial", ["dangling", "working-link", "regular-file", "missing"])
def test_worker_repairs_only_missing_ffmpeg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, initial: str
) -> None:
    binary, bundled, external = (tmp_path / name for name in ("ffmpeg", "bundled", "external"))
    bundled.touch()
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
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(worker.importlib.util, "find_spec", lambda _: None)
    monkeypatch.setattr(imageio_ffmpeg, "get_ffmpeg_exe", lambda: str(bundled))
    load, separate = Mock(return_value=(None, None)), Mock()
    monkeypatch.setattr(worker, "load_model", load)
    monkeypatch.setattr(worker, "separate", separate)

    worker.main()

    if initial == "regular-file":
        assert not binary.is_symlink()
        assert binary.read_text() == "existing executable"
    else:
        assert binary.readlink() == (external if initial == "working-link" else bundled)
    assert (
        json.loads((tmp_path / "output/raw-manifest.json").read_text())["model_sha256"] == identity
    )
    load.assert_called_once_with(model)
    separate.assert_called_once_with(json.loads(job.read_text()), None, None)
