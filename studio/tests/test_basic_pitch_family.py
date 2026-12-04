from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import mido
import numpy as np
import pytest
import soundfile as sf

from acoustic.note_model import MARGIN, OUTPUT_FRAMES, BasicPitch
from acoustic.transcription import GridTranscriber
from stem_transcription import write_candidates
from studio import main


def fake_model() -> BasicPitch:
    model = object.__new__(BasicPitch)
    activity = np.zeros((1, OUTPUT_FRAMES, 88), dtype=np.float32)
    attacks = np.zeros_like(activity)
    # A weak false positive and a strong true positive. Both meet minimum length.
    activity[0, MARGIN + 1 : MARGIN + 18, 19] = 0.40
    activity[0, MARGIN + 1 : MARGIN + 18, 24] = 0.60
    attacks[0, MARGIN + 1, (19, 24)] = 0.80
    model.session = Mock(run=Mock(return_value=(activity, attacks)))
    return model


def test_guitar_thresholds_do_not_change_other_families() -> None:
    model = fake_model()
    x = np.zeros(22050)
    baseline = model.predict(x)
    assert [n.pitch for n in baseline] == [40, 45]
    assert [n.pitch for n in model.predict(x, family="guitar")] == [45]
    for family in ("bass", "keys", "vocals"):
        assert model.predict(x, family=family) == baseline


def test_guitar_note_splits_require_stronger_attack() -> None:
    model = fake_model()
    activity, attacks = model.session.run.return_value
    activity.fill(0)
    attacks.fill(0)
    activity[0, MARGIN + 1 : MARGIN + 25, 24] = 0.8
    attacks[0, MARGIN + 1, 24] = 0.8
    attacks[0, MARGIN + 12, 24] = 0.6
    x = np.zeros(22050)
    assert len(model.predict(x)) == 2
    assert len(model.predict(x, family="guitar")) == 1


@pytest.mark.parametrize("mode", ("default", "ranker", "combined"))
def test_synth_admission_and_release_by_mode(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from acoustic import general_synth_pitch, note_release, synth_pitch

    release = Mock(side_effect=lambda _x, notes, *_args: notes)
    ranker = Mock(side_effect=lambda _x, notes: notes)
    combined = Mock(side_effect=lambda _x, notes, *_args: notes)
    monkeypatch.setattr(note_release, "refine_synth_releases", release)
    monkeypatch.setattr(synth_pitch, "refine_synth_pitches", ranker)
    monkeypatch.setattr(general_synth_pitch, "refine_general_synth_pitches", combined)
    model = fake_model()
    activity, attacks = model.session.run.return_value
    activity.fill(0)
    attacks.fill(0)
    activity[0, MARGIN + 1 : MARGIN + 9, 19] = 0.8
    activity[0, MARGIN + 1 : MARGIN + 13, 24] = 0.25
    attacks[0, MARGIN + 1, (19, 24)] = 0.8
    x = np.zeros(22050)
    assert [n.pitch for n in model.predict(x)] == [40]
    model.synth_pitch_ranker = mode == "ranker"
    model.synth_pitch_combined = mode == "combined"
    expected = [40] if mode == "default" else [45]
    assert [n.pitch for n in model.predict(x, family="synth")] == expected
    assert [n.pitch for n in release.call_args.args[1]] == expected
    assert release.call_count == 1
    assert ranker.call_count == int(mode == "ranker")
    assert combined.call_count == int(mode == "combined")
    assert [n.pitch for n in model.predict(x, family="brass")] == [45]
    assert release.call_count == 1


def test_grid_transcriber_routes_guitar_family() -> None:
    model = fake_model()
    predict = Mock(wraps=model.predict)
    model.predict = predict  # type: ignore[method-assign]
    x = np.zeros(22050)
    timeline: list[dict[str, Any]] = [
        {
            "bar": 1,
            "kind": "measure",
            "start": 0.0,
            "end": 1.0,
            "beats": [0.0, 0.5],
            "cell_starts": [0.0, 0.25, 0.5, 0.75],
        }
    ]
    GridTranscriber(model).transcribe("guitar", "user_supplied", x, timeline, 2)
    assert predict.call_args.kwargs == {"family": "guitar"}


def test_raw_stem_candidates_route_guitar_role(tmp_path: Path) -> None:
    model = fake_model()
    path = tmp_path / "guitar.flac"
    sf.write(path, np.zeros(22050), 22050)
    result = write_candidates(
        tmp_path,
        {
            "stem_paths": {"lead guitar": str(path)},
            "stems": {"lead guitar": {"path": path.name}},
        },
        ["lead guitar"],
        1.0,
        120,
        "basic-pitch",
        model,
        ([], 0, 0),
    )
    assert len(result) == 1
    record = json.loads((tmp_path / result[0]["notes"]["path"]).read_text())
    assert [n["pitch"] for n in record["notes"]] == [45]


@pytest.mark.parametrize(
    ("stem", "family", "base_role"),
    [
        ("guitar", "guitar", "pulse"),
        ("lead-guitar", "guitar", "harmony"),
        ("rhythm-guitar", "guitar", "harmony"),
        ("acoustic-guitar", "guitar", "pulse"),
        ("electric-guitar", "guitar", "pulse"),
        ("guitars", "guitar", "pulse"),
        ("synth", "synth", "harmony"),
        ("synth-lead", "synth", "harmony"),
        ("synth-pad", "synth", "harmony"),
        ("synthesizer", "synth", "harmony"),
        ("synthesiser", "synth", "harmony"),
        ("keys", "keys", "harmony"),
        ("keyboard", "keys", "harmony"),
        ("keyboards", "keys", "harmony"),
        ("piano", "keys", "harmony"),
        ("electric-piano", "keys", "harmony"),
        ("digital-piano", "keys", "harmony"),
        ("organ", "keys", "harmony"),
        ("harpsichord", "keys", "harmony"),
    ],
)
def test_full_studio_run_routes_stem_alias_without_changing_role(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stem: str,
    family: str,
    base_role: str,
) -> None:
    from acoustic import analyzer

    model = fake_model()
    activity, attacks = model.session.run.return_value
    # Legacy and default synth accept pitches 40/45/55; guitar rejects 40.
    activity[0, MARGIN + 1 : MARGIN + 18, 29] = 0.25
    activity[0, MARGIN + 1 : MARGIN + 9, 34] = 0.80
    attacks[0, MARGIN + 1, (29, 34)] = 0.80
    # A later long C-major triad exercises the actual ensemble harmony route.
    activity[0, MARGIN + 25 : MARGIN + 81, (39, 43, 46)] = 0.90
    attacks[0, MARGIN + 25, (39, 43, 46)] = 0.80
    expected = {
        "guitar": [45, 55, 60, 64, 67],
        "synth": [40, 45, 55, 60, 64, 67],
        "keys": [40, 45, 55, 60, 64, 67],
    }

    checkpoint = tmp_path / "nmp.onnx"
    checkpoint.touch()
    monkeypatch.setattr(analyzer, "MODEL", checkpoint)
    constructor = Mock(return_value=model)
    monkeypatch.setattr(analyzer, "BasicPitch", constructor)
    predict = Mock(wraps=model.predict)
    model.predict = predict  # type: ignore[method-assign]

    audio = tmp_path / "audio.flac"
    tone = 0.3 * np.sin(np.arange(44100) * (2 * np.pi * 110 / 44100))
    sf.write(audio, np.column_stack((tone, tone)), 44100)
    # Multi-stem auto analysis uses note harmony rather than the spectral map.
    # Silence cannot contribute harmonic evidence or hide an alias lookup miss.
    companion = tmp_path / "other.flac"
    sf.write(companion, np.zeros((44100, 2)), 44100)
    assert (
        main(
            [
                "run",
                str(audio),
                str(tmp_path / "library"),
                "--backend",
                "auto",
                "--bpm",
                "120",
                "--first-downbeat",
                "0",
                "--profile",
                "two-keys",
                "--stem",
                f"{stem}={audio}",
                "--stem",
                f"other={companion}",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    source_path = Path(result["source"])
    source = json.loads(source_path.read_text())
    assert source["note_model_status"] == "ready"
    constructor.assert_called_once_with(checkpoint)
    first, second = predict.call_args_list
    if family == "guitar":
        assert first.kwargs["family"] == family
        assert sorted(n.pitch for n in first.kwargs["guitar_baseline"]) == expected[family]
    else:
        assert first.kwargs == {"family": family}
    assert second.kwargs == {"family": "other"}
    assert [track["name"] for track in source["tracks"]] == [stem, "other"]
    track = source["tracks"][0]
    assert track["transcription_backend"] == "basic_pitch_onnx_and_spectrum"
    assert track["midi_kind"] == "raw_model_spans"
    assert sorted(n["pitch"] for n in track["model_notes"]) == expected[family]
    midi = mido.MidiFile(source_path.parent / track["midi_path"])
    assert midi.tracks[0].name.startswith(stem + " ")
    assert [m.program for m in midi.tracks[0] if m.type == "program_change"] == [
        {"guitar": 27, "keys": 0, "synth": 80}[family]
    ]
    assert any(c["symbol"] == "C" for c in source["ensemble_chord_candidates"])
    phrases = [p for p in source["phrases"] if p["instrument"] == stem]
    assert phrases and all(p["instrument"] == stem for p in phrases)
    assert all(p["base_role"] == base_role for p in phrases)
    assert all(p["id"].startswith(f"{stem}-") for p in phrases)
    assert (Path(result["arrangement"]) / "score.musicxml").is_file()
