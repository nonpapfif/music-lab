"""Studio opt-in family routing through the existing isolated Music Copy worker."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from acoustic.analyzer import AudioAnalyzer
from acoustic.features import RATE
from rearrange_studio.service import AnalysisOptions, StudioService
from studio import main


@pytest.fixture
def recording(tmp_path: Path) -> Path:
    path = tmp_path / "source.wav"
    sf.write(path, 0.2 * np.sin(2 * np.pi * 110 * np.arange(RATE * 2) / RATE), RATE)
    return path


@pytest.fixture
def worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    assets = tmp_path / "assets"
    (assets / "models/transcription").mkdir(parents=True)
    for name in ("bass_v2", "guitar_v1_5", "other_v1_5"):
        (assets / f"models/transcription/{name}.pth").touch()
    (assets / "vendor/tsumugi").mkdir(parents=True)
    monkeypatch.setenv("MCOPY_ASSETS_ROOT", str(assets))
    calls = tmp_path / "calls.jsonl"
    python = tmp_path / "fake-python"
    python.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "assert sys.argv[1:4] == ['-m', 'musiccopy.transcription.audio_worker', 'transcribe']\n"
        "assert not any(k in os.environ for k in "
        "['OPENAI_API_KEY', 'GEMINI_API_KEY', 'MVSEP_API_TOKEN'])\n"
        "part = sys.argv[sys.argv.index('--part') + 1]\n"
        "source = Path(sys.argv[sys.argv.index('--input') + 1])\n"
        "assert source.is_file()\n"
        f"with Path({str(calls)!r}).open('a') as f:\n"
        "    f.write(json.dumps({'part': part, 'source': source.name}) + '\\n')\n"
        "Path(sys.argv[sys.argv.index('--output') + 1]).write_text(json.dumps({"
        "'status': 'machine_candidates', 'notes': ["
        "{'pitch': 64, 'start_seconds': .24, 'end_seconds': .75},"
        "{'pitch': 67, 'start_seconds': 1.75, 'end_seconds': 2.1}]}))\n"
    )
    python.chmod(0o755)
    monkeypatch.setenv("MCOPY_PYTHON", str(python))
    return calls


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


@pytest.mark.parametrize(
    ("stem", "other", "flag", "part"),
    [
        ("lead-guitar", "bass", "guitar", "guitar"),
        ("rhythm-guitar", "bass", "guitar", "guitar"),
        ("synth-lead", "keys", "synth", "keyboard"),
        ("synth-pad", "keys", "synth", "keyboard"),
        ("digital-piano", "synth-lead", "keys", "keyboard"),
        ("organ", "synth-lead", "keys", "keyboard"),
    ],
)
def test_opt_in_routes_only_requested_family(
    tmp_path: Path,
    recording: Path,
    worker: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    stem: str,
    other: str,
    flag: str,
    part: str,
) -> None:
    for name in ("OPENAI_API_KEY", "GEMINI_API_KEY", "MVSEP_API_TOKEN"):
        monkeypatch.setenv(name, "fake")
    library = tmp_path / "runs"
    args = run_args(recording, library, stem, other)
    assert main(args) == 0
    baseline_result = json.loads(capsys.readouterr().out)
    assert main([*args, f"--tsumugi-{flag}"]) == 0
    result = json.loads(capsys.readouterr().out)
    source = json.loads(Path(result["source"]).read_text())
    baseline = json.loads(Path(baseline_result["source"]).read_text())
    assert source["timeline"] == baseline["timeline"]
    selected, unselected = source["tracks"]
    old_selected, old_unselected = baseline["tracks"]
    assert selected["name"] == stem and selected["sha256"] == old_selected["sha256"]
    assert [json.loads(line) for line in worker.read_text().splitlines()] == [
        {"part": part, "source": f"stem-{stem}.wav"}
    ]
    assert selected["transcription_backend"] == "tsumugi_and_spectrum"
    assert selected["midi_kind"] == "raw_model_spans"
    assert selected["model_notes"] == [
        {"pitch": 64, "start": 0.24, "end": 0.75, "score": 0.5},
        {"pitch": 67, "start": 1.75, "end": 2.0, "score": 0.5},
    ]
    for key in ("path", "midi_path"):
        assert Path(unselected.pop(key)).name == Path(old_unselected.pop(key)).name
    assert unselected == old_unselected
    selected_phrases = [p for p in source["phrases"] if p["instrument"] == stem]
    old_phrases = [p for p in baseline["phrases"] if p["instrument"] == stem]
    assert [p["id"] for p in selected_phrases] == [p["id"] for p in old_phrases]
    assert [p["base_role"] for p in selected_phrases] == [p["base_role"] for p in old_phrases]
    assert (Path(result["arrangement"]) / "score.musicxml").is_file()
    state = json.loads((library / result["session"] / "session.json").read_text())
    old = json.loads((library / baseline_result["session"] / "session.json").read_text())
    assert state[f"tsumugi_{flag}"] is True
    assert f"tsumugi_{flag}" not in old


@pytest.mark.parametrize(
    ("stem", "flag"), [("rhythm-guitar", "guitar"), ("synth-pad", "synth"), ("organ", "keys")]
)
def test_reanalysis_preserves_and_can_disable_opt_in(
    tmp_path: Path,
    recording: Path,
    worker: Path,
    capsys: pytest.CaptureFixture[str],
    stem: str,
    flag: str,
) -> None:
    library = tmp_path / "runs"
    assert main([*run_args(recording, library, stem), f"--tsumugi-{flag}"]) == 0
    key = json.loads(capsys.readouterr().out)["session"]
    service = StudioService(library)
    field = f"tsumugi_{flag}"
    options = AnalysisOptions("dsp", bpm=120, first_downbeat=0)
    try:
        for opt, selected in (
            (options, True),
            (
                replace(
                    options,
                    tsumugi_guitar=False if flag == "guitar" else None,
                    tsumugi_synth=False if flag == "synth" else None,
                    tsumugi_keys=False if flag == "keys" else None,
                ),
                False,
            ),
            (options, False),
        ):
            state = service.detail(key)
            service.reanalyze(key, state["revision"], opt).future.result(timeout=30)
            state = service.detail(key)
            assert state["status"] == "ready", state["error"]
            assert state[field] is selected
            expected = "tsumugi_and_spectrum" if selected else "dsp"
            assert state["document"]["tracks"][0]["transcription_backend"] == expected
    finally:
        service.jobs.close()


def test_missing_keyboard_model_fails_before_separation(
    tmp_path: Path, recording: Path, worker: Path
) -> None:
    (tmp_path / "assets/models/transcription/other_v1_5.pth").unlink()
    separator = Mock()
    analyzer = AudioAnalyzer(separator=separator)
    with pytest.raises(FileNotFoundError, match="Tsumugi keyboard checkpoint"):
        analyzer.analyze(recording, tmp_path / "out", backend="demucs", tsumugi_synth=True)
    separator.extract.assert_not_called()


def test_missing_requested_family_does_not_run_other_specialist(
    tmp_path: Path, recording: Path, worker: Path
) -> None:
    with pytest.raises(ValueError, match="requires a synth stem"):
        AudioAnalyzer().analyze(
            recording,
            tmp_path / "out",
            stems={"guitar": recording},
            backend="dsp",
            tsumugi_guitar=True,
            tsumugi_synth=True,
        )
    assert not worker.exists()


def test_combined_opt_ins_keep_basic_pitch_for_unselected_bass(
    tmp_path: Path,
    recording: Path,
    worker: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from acoustic import analyzer
    from acoustic.note_model import NoteSpan

    checkpoint = tmp_path / "nmp.onnx"
    checkpoint.touch()
    monkeypatch.setattr(analyzer, "MODEL", checkpoint)
    predict = Mock(return_value=[NoteSpan(40, 0.1, 0.5, 0.8)])
    constructor = Mock(return_value=Mock(predict=predict))
    monkeypatch.setattr(analyzer, "BasicPitch", constructor)
    args = run_args(recording, tmp_path / "runs", "rhythm-guitar", "synth-pad", "piano", "bass")
    args[args.index("dsp")] = "auto"
    assert main([*args, "--tsumugi-guitar", "--tsumugi-synth", "--tsumugi-keys"]) == 0
    source = json.loads(Path(json.loads(capsys.readouterr().out)["source"]).read_text())
    assert source["note_model_status"] == "ready"
    constructor.assert_called_once_with(checkpoint)
    predict.assert_called_once()
    assert [json.loads(line)["part"] for line in worker.read_text().splitlines()] == [
        "guitar",
        "keyboard",
        "keyboard",
    ]
    assert [t["transcription_backend"] for t in source["tracks"]] == [
        "tsumugi_and_spectrum",
        "tsumugi_and_spectrum",
        "tsumugi_and_spectrum",
        "basic_pitch_onnx_and_spectrum",
    ]
