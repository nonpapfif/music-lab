"""Studio opt-in family routing through the existing isolated Music Copy worker."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from acoustic.analyzer import AudioAnalyzer
from acoustic.features import RATE
from acoustic.media import decode
from acoustic.note_model import BasicPitch, NoteSpan
from musiccopy.transcription.audio_worker import load_worker_audio
from rearrange_studio.service import AnalysisOptions, Recording, StudioService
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


@pytest.mark.parametrize("kind", ["mono", "stereo", "surround", "m4a"])
def test_worker_audio_preserves_supported_formats_and_all_channels(
    tmp_path: Path, recording: Path, kind: str
) -> None:
    mono, rate = sf.read(recording, dtype="float32")
    source = recording
    if kind == "stereo":
        source = tmp_path / "stereo.wav"
        sf.write(source, np.column_stack((mono, -mono)), rate)
    elif kind == "surround":
        source = tmp_path / "surround.wav"
        sf.write(
            source, np.column_stack((np.zeros_like(mono), np.zeros_like(mono), mono, mono)), rate
        )
    elif kind == "m4a":
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            pytest.skip("FFmpeg is required for the AAC fixture")
        source = tmp_path / "synth.m4a"
        subprocess.run(
            [ffmpeg, "-v", "error", "-i", str(recording), "-c:a", "aac", str(source)],
            check=True,
        )
    original = source.read_bytes()
    paths = []

    def stock_loader(path: Path, *, target_sample_rate: int) -> np.ndarray:
        assert target_sample_rate == RATE
        paths.append(path)
        signal, _ = sf.read(path, dtype="float32", always_2d=True)
        return signal[:, :2]

    signal = load_worker_audio(source, RATE, stock_loader)
    assert source.read_bytes() == original
    assert len(paths) == 1
    if kind in ("mono", "stereo"):
        assert paths == [source]
        expected, _ = sf.read(source, dtype="float32", always_2d=True)
        np.testing.assert_array_equal(signal, expected)
    else:
        assert paths[0] != source and not paths[0].exists()
        assert signal.shape[1] == 1
        np.testing.assert_allclose(signal[:, 0], decode(source), atol=1e-7)
        assert np.max(np.abs(signal)) > 0.05


@pytest.mark.parametrize(
    "mode", ["automatic", "disabled", "assets_missing", "dsp", "ranker", "combined"]
)
def test_auto_synth_selection(
    tmp_path: Path, recording: Path, worker: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    checkpoint = tmp_path / "nmp.onnx"
    checkpoint.touch()
    model = Mock(spec=BasicPitch)
    model.predict.return_value = [NoteSpan(57, 0.2, 0.8, 0.75)]
    monkeypatch.setattr("acoustic.analyzer.MODEL", checkpoint)
    constructor = Mock(return_value=model)
    monkeypatch.setattr("acoustic.analyzer.BasicPitch", constructor)
    if mode == "assets_missing":
        monkeypatch.setenv("MCOPY_PYTHON", str(tmp_path / "unavailable-python"))
    source = AudioAnalyzer().analyze(
        recording,
        tmp_path / "out",
        stems={"synth": recording},
        backend="dsp" if mode == "dsp" else "auto",
        bpm=120,
        first_downbeat=0,
        tsumugi_synth=False if mode == "disabled" else None,
        synth_pitch_ranker=mode == "ranker",
        synth_pitch_combined=mode == "combined",
    )
    track = source["tracks"][0]
    if mode == "automatic":
        assert source["synth_transcription_status"] == "tsumugi_selected"
        assert track["transcription_backend"] == "tsumugi_and_spectrum"
        assert track["model_notes"][0]["pitch"] == 64
        assert worker.exists()
        constructor.assert_not_called()
    elif mode == "dsp":
        assert track["transcription_backend"] == "dsp"
        assert not worker.exists()
        constructor.assert_not_called()
    else:
        assert track["transcription_backend"] == "basic_pitch_onnx_and_spectrum"
        assert track["model_notes"] == [{"pitch": 57, "start": 0.2, "end": 0.8, "score": 0.75}]
        assert model.predict.call_args.kwargs == {"family": "synth"}
        assert not worker.exists()
        if mode == "assets_missing":
            assert source["synth_transcription_status"] == "tsumugi_assets_absent"
        if mode in ("ranker", "combined"):
            assert source[f"synth_pitch_{mode}"] is True


def test_auto_synth_worker_failure_is_not_silently_retried(
    tmp_path: Path, recording: Path, worker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "acoustic.analyzer.transcribe_part", Mock(side_effect=RuntimeError("worker failed"))
    )
    with pytest.raises(RuntimeError, match="worker failed"):
        AudioAnalyzer().analyze(
            recording, tmp_path / "out", stems={"synth": recording}, bpm=120, first_downbeat=0
        )


@pytest.mark.parametrize("disabled", [False, True])
def test_model_assisted_cli_and_reanalysis_preserve_synth_selection(
    tmp_path: Path,
    recording: Path,
    worker: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    disabled: bool,
) -> None:
    checkpoint = tmp_path / "nmp.onnx"
    checkpoint.touch()
    model = Mock(spec=BasicPitch)
    model.predict.return_value = [NoteSpan(57, 0.2, 0.8, 0.75)]
    monkeypatch.setattr("acoustic.analyzer.MODEL", checkpoint)
    monkeypatch.setattr("acoustic.analyzer.BasicPitch", Mock(return_value=model))
    library = tmp_path / "library"
    args = run_args(recording, library, "synth-pad", "piano")
    args[args.index("dsp")] = "auto"
    if disabled:
        args.append("--no-tsumugi-synth")
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    service = StudioService(library)
    key = result["session"]
    options = AnalysisOptions("auto", bpm=120, first_downbeat=0)
    expected = "basic_pitch_onnx_and_spectrum" if disabled else "tsumugi_and_spectrum"
    try:
        state = service.jobs.state(key)
        assert state["tsumugi_synth"] is (False if disabled else None)
        source = json.loads((library / key / state["source"]).read_text())
        assert [t["transcription_backend"] for t in source["tracks"]] == [
            expected,
            "basic_pitch_onnx_and_spectrum",
        ]
        service.reanalyze(key, state["revision"], options).future.result()
        state = service.jobs.state(key)
        assert state["tsumugi_synth"] is (False if disabled else None)
        source = json.loads((library / key / state["source"]).read_text())
        assert source["tracks"][0]["transcription_backend"] == expected
        # Legacy sessions omitted the synth flag. Preserve the old behavior.
        session = library / key / "session.json"
        saved = json.loads(session.read_text())
        saved.pop("tsumugi_synth")
        session.write_text(json.dumps(saved))
        service.reanalyze(key, state["revision"], options).future.result()
        state = service.jobs.state(key)
        source = json.loads((library / key / state["source"]).read_text())
        assert source["tracks"][0]["transcription_backend"] == "basic_pitch_onnx_and_spectrum"
    finally:
        service.jobs.close()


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
    if flag == "synth":
        assert old["tsumugi_synth"] is None
    else:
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
            assert state["steps_per_beat"] == state["document"]["steps_per_beat"] == 4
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
    assert not (tmp_path / "out").exists()


def test_missing_explicit_stem_rejected_before_session_import(
    tmp_path: Path, recording: Path, worker: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    library = tmp_path / "runs"
    args = run_args(recording, library, "guitar")
    assert main([*args, "--tsumugi-synth"]) == 1
    assert "requires a synth stem" in capsys.readouterr().err
    assert not list(library.glob("*/session.json"))
    assert not worker.exists()
    service = StudioService(library)
    try:
        with recording.open("rb") as mix, recording.open("rb") as stem:
            with pytest.raises(ValueError, match="requires a synth stem"):
                service.import_audio(
                    Recording(recording.name, mix),
                    [("guitar", Recording(recording.name, stem))],
                    AnalysisOptions(tsumugi_synth=True),
                )
            assert mix.tell() == stem.tell() == 0
        assert service.library() == []
    finally:
        service.jobs.close()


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


@pytest.mark.parametrize("mode", ["ranker", "combined"])
@pytest.mark.parametrize("with_keys", [False, True])
def test_conflicting_synth_options_are_rejected_before_workers(
    tmp_path: Path,
    recording: Path,
    worker: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    with_keys: bool,
) -> None:
    from acoustic import analyzer

    basic = Mock()
    monkeypatch.setattr(analyzer, "BasicPitch", basic)
    names = ("synth-pad", "digital-piano") if with_keys else ("synth-pad",)
    args = run_args(recording, tmp_path / "cli", *names)
    args[args.index("dsp")] = "auto"
    with pytest.raises(SystemExit) as error:
        main([*args, "--tsumugi-synth", f"--synth-pitch-{mode}"])
    assert error.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err
    with pytest.raises(ValueError, match="Choose one synth pitch decoder"):
        AudioAnalyzer().analyze(
            recording,
            tmp_path / "analysis",
            stems=dict.fromkeys(names, recording),
            tsumugi_synth=True,
            synth_pitch_ranker=mode == "ranker",
            synth_pitch_combined=mode == "combined",
        )
    service = StudioService(tmp_path / "service")
    try:
        with (
            recording.open("rb") as mix,
            recording.open("rb") as stem,
            pytest.raises(ValueError, match="Choose one synth pitch decoder"),
        ):
            service.import_audio(
                Recording(recording.name, mix),
                [(name, Recording(recording.name, stem)) for name in names],
                AnalysisOptions(
                    tsumugi_synth=True,
                    synth_pitch_ranker=mode == "ranker",
                    synth_pitch_combined=mode == "combined",
                ),
            )
    finally:
        service.jobs.close()
    assert not worker.exists()
    basic.assert_not_called()


@pytest.mark.parametrize("mode", ["ranker", "combined"])
@pytest.mark.parametrize("with_keys", [False, True])
def test_switching_saved_synth_decoder_requires_explicit_disable(
    tmp_path: Path,
    recording: Path,
    worker: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    with_keys: bool,
) -> None:
    from acoustic import analyzer
    from acoustic.note_model import BasicPitch, NoteSpan

    model = object.__new__(BasicPitch)
    model.predict = Mock(return_value=[NoteSpan(72, 0.24, 0.75, 0.8)])  # type: ignore[method-assign]
    constructor = Mock(return_value=model)
    checkpoint = tmp_path / "nmp.onnx"
    checkpoint.touch()
    monkeypatch.setattr(analyzer, "MODEL", checkpoint)
    monkeypatch.setattr(analyzer, "BasicPitch", constructor)
    library = tmp_path / "runs"
    names = ("synth-pad", "digital-piano") if with_keys else ("synth-pad",)
    args = run_args(recording, library, *names)
    args[args.index("dsp")] = "auto"
    assert main([*args, "--tsumugi-synth"]) == 0
    key = json.loads(capsys.readouterr().out)["session"]
    flag = f"synth_pitch_{mode}"
    service = StudioService(library)
    options = AnalysisOptions(bpm=120, first_downbeat=0, steps_per_beat=4)
    pitch_options = replace(
        options, synth_pitch_ranker=mode == "ranker", synth_pitch_combined=mode == "combined"
    )
    try:
        state = service.detail(key)
        before = worker.read_text()
        constructor.reset_mock()
        with pytest.raises(ValueError, match="disable the prior selection explicitly"):
            service.reanalyze(key, state["revision"], pitch_options)
        assert service.detail(key) == state
        assert worker.read_text() == before
        constructor.assert_not_called()

        service.reanalyze(
            key, state["revision"], replace(pitch_options, tsumugi_synth=False)
        ).future.result(timeout=90)
        state = service.detail(key)
        assert state["status"] == "ready", state.get("error")
        assert state[flag] is True and state["tsumugi_synth"] is False
        assert state["document"][flag] is True
        assert state["document"]["tracks"][0]["model_notes"][0]["pitch"] == 72

        constructor.reset_mock()
        with pytest.raises(ValueError, match="disable the prior selection explicitly"):
            service.reanalyze(key, state["revision"], replace(options, tsumugi_synth=True))
        assert service.detail(key) == state
        assert worker.read_text() == before
        constructor.assert_not_called()
        service.reanalyze(
            key,
            state["revision"],
            replace(
                options,
                tsumugi_synth=True,
                synth_pitch_ranker=False,
                synth_pitch_combined=False,
            ),
        ).future.result(timeout=90)
        state = service.detail(key)
        assert state["status"] == "ready", state.get("error")
        assert state[flag] is False and state["tsumugi_synth"] is True
        assert flag not in state["document"]
        assert state["document"]["tracks"][0]["transcription_backend"] == "tsumugi_and_spectrum"
    finally:
        service.jobs.close()


def test_tsumugi_guitar_evidence_independent_of_other_family_decoders(
    tmp_path: Path,
    recording: Path,
    worker: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from acoustic import analyzer, guitar_techniques
    from acoustic.guitar_string_evidence import project_scores
    from acoustic.note_model import BasicPitch, NoteSpan

    model = object.__new__(BasicPitch)
    model.predict = Mock(return_value=[NoteSpan(72, 0.24, 0.75, 0.8)])  # type: ignore[method-assign]
    checkpoint = tmp_path / "nmp.onnx"
    checkpoint.touch()
    monkeypatch.setattr(analyzer, "MODEL", checkpoint)
    monkeypatch.setattr(analyzer, "BasicPitch", Mock(return_value=model))
    # Exercise the real projection and metadata contract without loading TabCNN.
    strings = Mock(
        side_effect=lambda _, phrases, timeline: project_scores(
            phrases, timeline, np.full((100, 6, 21), 1 / 21, dtype=np.float32)
        )
    )
    monkeypatch.setattr(analyzer, "add_string_evidence", strings)
    strict, palm, pull = Mock(), Mock(), Mock()
    monkeypatch.setattr(guitar_techniques, "add_strict_palm_evidence", strict)
    monkeypatch.setattr(guitar_techniques, "add_technique_evidence", palm)
    monkeypatch.setattr(guitar_techniques, "add_motion_evidence", pull)
    evidence = []
    for names, additional, status in (
        (("rhythm-guitar",), [], "no_eligible_instrument"),
        (("rhythm-guitar", "digital-piano"), [], "ready"),
        (("rhythm-guitar", "digital-piano"), ["--tsumugi-keys"], "no_eligible_instrument"),
    ):
        args = run_args(recording, tmp_path / "runs", *names)
        args[args.index("dsp")] = "auto"
        assert main([*args, "--tsumugi-guitar", *additional]) == 0
        result = json.loads(capsys.readouterr().out)
        source = json.loads(Path(result["source"]).read_text())
        assert source["note_model_status"] == status
        assert source["tracks"][0]["transcription_backend"] == "tsumugi_and_spectrum"
        assert "guitar_palm_mute" not in source and "guitar_pull_off" not in source
        phrases = [p for p in source["phrases"] if p["instrument"] == "rhythm-guitar"]
        assert any(p.get("guitar_string_evidence") for p in phrases)
        evidence.append(
            (
                source["tracks"][0]["model_notes"],
                [(p["id"], p["cells"], p.get("guitar_string_evidence")) for p in phrases],
            )
        )
    assert evidence[0] == evidence[1] == evidence[2]
    assert strings.call_count == 3
    strict.assert_not_called()
    palm.assert_not_called()
    pull.assert_not_called()
    assert len(worker.read_text().splitlines()) == 4


@pytest.mark.parametrize("cue", ["palm-mute", "pull-off"])
@pytest.mark.parametrize("with_keys", [False, True])
def test_tsumugi_guitar_rejects_unsupported_technique_opt_in(
    tmp_path: Path,
    recording: Path,
    worker: Path,
    capsys: pytest.CaptureFixture[str],
    cue: str,
    with_keys: bool,
) -> None:
    library = tmp_path / "runs"
    names = ("rhythm-guitar", "digital-piano") if with_keys else ("rhythm-guitar",)
    args = run_args(recording, library, *names)
    with pytest.raises(SystemExit) as error:
        main([*args, "--tsumugi-guitar", f"--guitar-{cue}"])
    assert error.value.code == 2
    assert "these cues require Basic Pitch guitar notes" in capsys.readouterr().err
    assert not list(library.glob("*/session.json"))
    assert not worker.exists()
    assert main([*args, "--tsumugi-guitar"]) == 0
    key = json.loads(capsys.readouterr().out)["session"]
    service = StudioService(library)
    try:
        state = service.detail(key)
        before = worker.read_text()
        with pytest.raises(ValueError, match="these cues require Basic Pitch guitar notes"):
            service.reanalyze(
                key,
                state["revision"],
                AnalysisOptions(
                    "dsp", guitar_palm_mute=cue == "palm-mute", guitar_pull_off=cue == "pull-off"
                ),
            )
        assert service.detail(key) == state
        assert worker.read_text() == before
    finally:
        service.jobs.close()
