import hashlib
import io
import runpy
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from acoustic import note_model


@pytest.mark.parametrize("args", [["--help"], [], ["--unknown"]])
def test_setup_model_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    args: list[str],
) -> None:
    destination = tmp_path / "model.onnx"
    data = b"fake checkpoint"
    download = Mock(return_value=io.BytesIO(data))
    monkeypatch.setattr("urllib.request.urlopen", download)
    monkeypatch.setattr(note_model, "MODEL", destination)
    monkeypatch.setattr(note_model, "SHA256", hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(sys, "argv", ["acoustic.setup_model", *args])

    if args:
        with pytest.raises(SystemExit) as result:
            runpy.run_module("acoustic.setup_model", run_name="__main__")
        download.assert_not_called()
        assert not destination.exists()
        captured = capsys.readouterr()
        if args == ["--help"]:
            assert result.value.code == 0
            assert "usage:" in captured.out
            assert "Basic Pitch" in captured.out
        else:
            assert result.value.code == 2
            assert "unrecognized arguments" in captured.err
    else:
        runpy.run_module("acoustic.setup_model", run_name="__main__")
        download.assert_called_once()
        assert destination.read_bytes() == data
        assert capsys.readouterr().out == f"{destination}\n"
