"""Opt-in bass source integration, using a fake external Music Copy worker."""

import json
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from acoustic.features import RATE
from acoustic.note_model import NoteSpan
from acoustic.tsumugi import transcribe_bass
from rearrange_studio.service import AnalysisOptions, StudioService
from studio import main


@pytest.fixture
def recording(tmp_path: Path) -> Path:
    path = tmp_path / "excerpt.wav"
    sf.write(path, 0.2 * np.sin(2 * np.pi * 82.41 * np.arange(RATE * 2) / RATE), RATE)
    return path


@pytest.fixture
def worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "assets"
    model = root / "models/transcription/bass_v2.pth"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"fake checkpoint")
    (root / "vendor/tsumugi").mkdir(parents=True)
    monkeypatch.setenv("MCOPY_ASSETS_ROOT", str(root))
    python = tmp_path / "fake-python"
    python.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "assert sys.argv[1:4] == ['-m', 'musiccopy.transcription.audio_worker', 'transcribe']\n"
        "assert sys.argv[sys.argv.index('--part') + 1] == 'bass'\n"
        "assert Path(sys.argv[sys.argv.index('--input') + 1]).is_file()\n"
        "assert not any(k in os.environ for k in"
        " ['OPENAI_API_KEY', 'GEMINI_API_KEY', 'MVSEP_API_TOKEN'])\n"
        "Path(sys.argv[sys.argv.index('--output') + 1]).write_text(json.dumps({"
        "'status': 'machine_candidates', 'notes': ["
        "{'pitch': 40, 'start_seconds': .24, 'end_seconds': .49},"
        "{'pitch': 40, 'start_seconds': .50, 'end_seconds': .99},"
        "{'pitch': 43, 'start_seconds': 1.75, 'end_seconds': 2.1}]}))\n"
    )
    python.chmod(0o755)
    monkeypatch.setenv("MCOPY_PYTHON", str(python))
    return model


def run_args(recording: Path, library: Path, *stems: str) -> list[str]:
    return [
        "run",
        str(recording),
        str(library),
        "--backend",
        "dsp",
        "--bpm",
        "120",
        "--first-downbeat",
        "0",
        *(value for stem in stems for value in ("--stem", f"{stem}={recording}")),
    ]


@pytest.mark.parametrize("steps", [2, 4])
def test_opt_in_bass_only(
    tmp_path: Path,
    recording: Path,
    worker: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    steps: int,
) -> None:
    for name in ("OPENAI_API_KEY", "GEMINI_API_KEY", "MVSEP_API_TOKEN"):
        monkeypatch.setenv(name, "fake")
    library = tmp_path / "runs"
    args = run_args(recording, library, "bass", "guitar")
    if steps == 2:
        args.extend(["--steps-per-beat", "2"])
    assert main(args) == 0
    default_result = json.loads(capsys.readouterr().out)
    assert main([*args, "--tsumugi-bass"]) == 0
    result = json.loads(capsys.readouterr().out)
    source = json.loads(Path(result["source"]).read_text())
    default = json.loads(Path(default_result["source"]).read_text())
    assert source["timeline"] == default["timeline"]
    assert source["steps_per_beat"] == steps
    bass, guitar = source["tracks"]
    default_bass, default_guitar = default["tracks"]
    assert bass["sha256"] == default_bass["sha256"]
    for key in ("path", "midi_path"):
        assert Path(guitar[key]).name == Path(default_guitar[key]).name
        guitar.pop(key)
        default_guitar.pop(key)
    assert guitar == default_guitar
    assert bass["transcription_backend"] == "tsumugi_and_spectrum"
    assert bass["model_notes"] == [
        {"pitch": 40, "start": 0.24, "end": 0.49, "score": 0.5},
        {"pitch": 40, "start": 0.50, "end": 0.99, "score": 0.5},
        {"pitch": 43, "start": 1.75, "end": 2.0, "score": 0.5},
    ]
    phrase = next(p for p in source["phrases"] if p["instrument"] == "bass")
    if steps == 2:
        assert phrase["cells"] == [[], [40], [40], [40], [], [], [], [43]]
        assert phrase["continuations"] == [[], [], [], [40], [], [], [], []]
    else:
        assert phrase["cells"] == [[], [], *[[40]] * 6, *[[]] * 6, [43], [43]]
        assert phrase["continuations"] == [
            [],
            [],
            [],
            [40],
            [],
            [40],
            [40],
            [40],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [43],
        ]
    state = json.loads((library / result["session"] / "session.json").read_text())
    assert state["tsumugi_bass"] is True
    old = json.loads((library / default_result["session"] / "session.json").read_text())
    assert "tsumugi_bass" not in old


@pytest.mark.parametrize(
    ("pitch", "start", "end", "valid"),
    [
        (40, 0.5, 0.5, True),
        (40, 0, 0, True),
        (40, -0.5, -0.5, False),
        (40, 0.5, 0.4, False),
        (40, float("nan"), float("nan"), False),
        (40, float("inf"), float("inf"), False),
        (128, 0.5, 0.5, False),
    ],
)
def test_zero_length_and_invalid_worker_notes(
    tmp_path: Path,
    recording: Path,
    worker: Path,
    monkeypatch: pytest.MonkeyPatch,
    pitch: int,
    start: float,
    end: float,
    valid: bool,
) -> None:
    output = tmp_path / "notes.json"
    output.write_text(
        json.dumps(
            {
                "status": "machine_candidates",
                "notes": [
                    {"pitch": 40, "start_seconds": 0.1, "end_seconds": 0.4},
                    {"pitch": pitch, "start_seconds": start, "end_seconds": end},
                    {"pitch": 43, "start_seconds": 1.75, "end_seconds": 2.1},
                ],
            }
        )
    )
    monkeypatch.setattr("acoustic.tsumugi.subprocess.run", Mock(return_value=Mock(returncode=0)))
    if valid:
        assert transcribe_bass(recording, output, 2.0) == [
            NoteSpan(40, 0.1, 0.4, 0.5),
            NoteSpan(43, 1.75, 2.0, 0.5),
        ]
    else:
        with pytest.raises(ValueError, match="Invalid Tsumugi bass note"):
            transcribe_bass(recording, output, 2.0)


def test_missing_model_fails(
    tmp_path: Path, recording: Path, worker: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    worker.unlink()
    args = run_args(recording, tmp_path / "runs", "bass")
    assert main([*args, "--tsumugi-bass"]) == 1
    assert "Tsumugi bass checkpoint" in capsys.readouterr().err


def test_no_bass_stem_fails(
    tmp_path: Path, recording: Path, worker: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = run_args(recording, tmp_path / "runs", "guitar")
    assert main([*args, "--tsumugi-bass"]) == 1
    assert "requires a bass stem" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("problem", "error"),
    [
        ("interpreter", "Music Copy interpreter"),
        ("vendor", "Tsumugi vendor code"),
        ("worker", "Tsumugi bass worker exited"),
    ],
)
def test_unavailable_worker_fails(
    tmp_path: Path,
    recording: Path,
    worker: Path,
    capsys: pytest.CaptureFixture[str],
    problem: str,
    error: str,
) -> None:
    python = tmp_path / "fake-python"
    if problem == "interpreter":
        python.unlink()
    elif problem == "vendor":
        (tmp_path / "assets/vendor/tsumugi").rmdir()
    else:
        python.write_text(f"#!{sys.executable}\nraise RuntimeError('fake model failure')\n")
    assert main([*run_args(recording, tmp_path / "runs", "bass"), "--tsumugi-bass"]) == 1
    assert error in capsys.readouterr().err


def test_auto_keeps_basic_pitch_for_guitar(
    tmp_path: Path,
    recording: Path,
    worker: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from acoustic import analyzer

    monkeypatch.setattr(analyzer, "MODEL", worker)
    predict = Mock(return_value=[NoteSpan(64, 0, 0.5, 0.8)])
    monkeypatch.setattr(analyzer, "BasicPitch", Mock(return_value=Mock(predict=predict)))
    args = run_args(recording, tmp_path / "runs", "bass", "guitar")
    args[args.index("dsp")] = "auto"
    assert main([*args, "--tsumugi-bass"]) == 0
    predict.assert_called_once()
    result = json.loads(capsys.readouterr().out)
    bass, guitar = json.loads(Path(result["source"]).read_text())["tracks"]
    assert bass["transcription_backend"] == "tsumugi_and_spectrum"
    assert guitar["transcription_backend"] == "basic_pitch_onnx_and_spectrum"


def test_empty_worker_notes_do_not_fall_back(
    tmp_path: Path,
    recording: Path,
    worker: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    python = tmp_path / "fake-python"
    python.write_text(
        f"#!{sys.executable}\n"
        "import sys\nfrom pathlib import Path\n"
        "Path(sys.argv[sys.argv.index('--output') + 1]).write_text("
        '\'{"status": "machine_candidates", "notes": []}\')\n'
    )
    assert main([*run_args(recording, tmp_path / "runs", "bass"), "--tsumugi-bass"]) == 0
    result = json.loads(capsys.readouterr().out)
    bass = json.loads(Path(result["source"]).read_text())["tracks"][0]
    assert bass["transcription_backend"] == "tsumugi_and_spectrum"
    assert bass["events"] == bass["model_notes"] == []


def test_reanalysis_inherits_saved_bass_source(
    tmp_path: Path,
    recording: Path,
    worker: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    library = tmp_path / "runs"
    args = run_args(recording, library, "bass")
    assert main([*args, "--tsumugi-bass"]) == 0
    key = json.loads(capsys.readouterr().out)["session"]
    service = StudioService(library)
    try:
        state = service.detail(key)
        for options, selected in (
            (AnalysisOptions("dsp", bpm=120, first_downbeat=0), True),
            (AnalysisOptions("dsp", bpm=120, first_downbeat=0, tsumugi_bass=False), False),
            (AnalysisOptions("dsp", bpm=120, first_downbeat=0), False),
            (AnalysisOptions("dsp", bpm=120, first_downbeat=0, tsumugi_bass=True), True),
        ):
            service.reanalyze(key, state["revision"], options).future.result(timeout=30)
            state = service.detail(key)
            assert state["status"] == "ready", state["error"]
            assert state["tsumugi_bass"] is selected
            expected = "tsumugi_and_spectrum" if selected else "dsp"
            assert state["document"]["tracks"][0]["transcription_backend"] == expected

        assert main(args) == 0
        default_key = json.loads(capsys.readouterr().out)["session"]
        default_state = service.detail(default_key)
        service.reanalyze(
            default_key, default_state["revision"], AnalysisOptions("dsp", bpm=120)
        ).future.result(timeout=30)
        default_state = service.detail(default_key)
        assert default_state["status"] == "ready", default_state["error"]
        assert "tsumugi_bass" not in default_state
        assert default_state["document"]["tracks"][0]["transcription_backend"] == "dsp"
    finally:
        service.jobs.close()


def test_retry_inherits_saved_bass_source(tmp_path: Path, recording: Path, worker: Path) -> None:
    library = tmp_path / "runs"
    worker.unlink()
    assert main([*run_args(recording, library, "bass"), "--tsumugi-bass"]) == 1
    service = StudioService(library)
    try:
        key = service.library()[0]["id"]
        assert service.detail(key)["tsumugi_bass"] is True
        worker.write_bytes(b"fake checkpoint")
        service.retry(key).future.result(timeout=30)
        state = service.detail(key)
        assert state["status"] == "ready", state["error"]
        assert state["tsumugi_bass"] is True
        assert state["steps_per_beat"] == state["document"]["steps_per_beat"] == 4
        assert state["document"]["tracks"][0]["transcription_backend"] == "tsumugi_and_spectrum"
    finally:
        service.jobs.close()


@pytest.mark.parametrize(
    ("asset", "error"),
    [
        ("fake-python", "Music Copy interpreter"),
        ("assets/models/transcription/bass_v2.pth", "Tsumugi bass checkpoint"),
        ("assets/vendor/tsumugi", "Tsumugi vendor code"),
    ],
)
def test_missing_assets_fail_before_separation(
    tmp_path: Path, recording: Path, worker: Path, asset: str, error: str
) -> None:
    from acoustic.analyzer import AudioAnalyzer

    missing = tmp_path / asset
    if missing.is_dir():
        missing.rmdir()
    else:
        missing.unlink()
    separator = Mock()
    separator.extract.side_effect = RuntimeError("separator called")
    analyzer = AudioAnalyzer(separator=separator)
    with pytest.raises(FileNotFoundError, match=error):
        analyzer.analyze(recording, tmp_path / "opted-in", backend="demucs", tsumugi_bass=True)
    separator.extract.assert_not_called()
    with pytest.raises(RuntimeError, match="separator called"):
        analyzer.analyze(recording, tmp_path / "default", backend="demucs")
    separator.extract.assert_called_once()


def test_unexecutable_interpreter_fails_before_separation(
    tmp_path: Path, recording: Path, worker: Path
) -> None:
    from acoustic.analyzer import AudioAnalyzer

    (tmp_path / "fake-python").chmod(0o644)
    separator = Mock()
    analyzer = AudioAnalyzer(separator=separator)
    with pytest.raises(FileNotFoundError, match="executable Music Copy interpreter"):
        analyzer.analyze(recording, tmp_path / "opted-in", backend="demucs", tsumugi_bass=True)
    separator.extract.assert_not_called()
