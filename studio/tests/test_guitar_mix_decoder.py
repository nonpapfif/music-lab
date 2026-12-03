from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from acoustic.guitar_mix_decoder import decode_guitar_mix
from acoustic.note_model import MARGIN, OUTPUT_FRAMES, BasicPitch
from acoustic.transcription import GridTranscriber
from research.guitar_mix_notes import STEP, Policy, decode_policy
from stem_transcription import write_candidates

SELECTED = Policy(frame=0.38, onset=0.70, minimum=4, anchor=7, method="onset", gap=2)


def model_with_short_note() -> BasicPitch:
    model = object.__new__(BasicPitch)
    frames = np.zeros((1, OUTPUT_FRAMES, 88), dtype=np.float32)
    attacks = np.zeros_like(frames)
    frames[0, MARGIN + 10 : MARGIN + 15, 19] = 0.7
    attacks[0, MARGIN + 10, 19] = 0.9
    model.session = Mock(run=Mock(return_value=(frames, attacks)))
    return model


def test_short_guitar_attacks_only_change_mixed_guitar() -> None:
    model = model_with_short_note()
    audio = np.zeros(22050)
    assert model.predict(audio, family="guitar") == []
    notes = model.predict(audio, family="guitar", guitar_from_mix=True)
    assert [note.pitch for note in notes] == [40]
    assert notes[0].start == 10 * STEP
    assert notes[0].end == 15 * STEP
    for family in ("keys", "bass", "synth", "other", "vocals", None):
        assert model.predict(audio, family=family, guitar_from_mix=True) == model.predict(
            audio, family=family
        )


def test_production_decoder_matches_frozen_experiment() -> None:
    rng = np.random.default_rng(20261203)
    activity = np.zeros((180, 88))
    attacks = np.zeros_like(activity)
    for _ in range(100):
        onset = int(rng.integers(0, 160))
        end = onset + int(rng.integers(1, 20))
        pitch = int(rng.integers(0, 88))
        activity[onset:end, pitch] = rng.uniform(0.25, 0.95, size=end - onset)
        attacks[onset, pitch] = rng.uniform(0.25, 1.0)
    count = int(180 * STEP * 22050)
    data = {"activity": activity, "attacks": attacks, "count": count}
    assert decode_guitar_mix(activity, attacks, count, STEP) == decode_policy(data, SELECTED)


def test_grid_transcriber_uses_context_only_for_guitar() -> None:
    model = model_with_short_note()
    audio = np.zeros(22050)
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
    ordinary = GridTranscriber(model).transcribe("guitar", "user_supplied", audio, timeline, 2)
    mixed = GridTranscriber(model, guitar_from_mix=True).transcribe(
        "lead-guitar", "user_supplied", audio, timeline, 2
    )
    piano = GridTranscriber(model, guitar_from_mix=True).transcribe(
        "piano", "user_supplied", audio, timeline, 2
    )
    assert ordinary["model_notes"] == []
    assert [n["pitch"] for n in mixed["model_notes"]] == [40]
    assert piano["model_notes"] == []


def test_analyzer_routes_aligned_accompaniment_to_guitar_decoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from acoustic import analyzer

    model = model_with_short_note()
    checkpoint = tmp_path / "nmp.onnx"
    checkpoint.touch()
    monkeypatch.setattr(analyzer, "MODEL", checkpoint)
    monkeypatch.setattr(analyzer, "BasicPitch", Mock(return_value=model))
    monkeypatch.setattr(analyzer, "add_string_evidence", Mock())
    paths = {}
    tone = 0.05 * np.sin(np.arange(44100) * (2 * np.pi * 110 / 44100))
    for stem in ("mix", "guitar", "piano"):
        path = tmp_path / f"{stem}.flac"
        sf.write(path, np.column_stack((tone, tone)), 44100)
        paths[stem] = path
    source = analyzer.AudioAnalyzer().analyze(
        paths["mix"],
        tmp_path / "analysis",
        bpm=120,
        first_downbeat=0,
        backend="auto",
        stems={name: paths[name] for name in ("guitar", "piano")},
    )
    tracks = {track["name"]: track for track in source["tracks"]}
    assert [note["pitch"] for note in tracks["guitar"]["model_notes"]] == [40]
    assert tracks["piano"]["model_notes"] == []


@pytest.mark.parametrize(
    ("companions", "model_id", "expected"),
    [
        (["piano"], "generated-fixture", [40]),
        (["drums"], "generated-fixture", [40]),
        (["rhythm-guitar"], "generated-fixture", []),
        ([], "guitar-bsroformer", [40]),
        ([], "bs-roformer-sw-fixed-installed", [40]),
        ([], "isolated", []),
    ],
)
def test_raw_guitar_context_does_not_require_selecting_companion(
    tmp_path: Path, companions: list[str], model_id: str, expected: list[int]
) -> None:
    paths = {}
    for stem in ["guitar", *companions]:
        path = tmp_path / f"{stem}.flac"
        sf.write(path, np.zeros(22050), 22050)
        paths[stem] = str(path)
    result = write_candidates(
        tmp_path,
        {
            "stem_paths": paths,
            "model": {"id": model_id},
            "stems": {name: {"path": path} for name, path in paths.items()},
        },
        ["guitar"],
        1.0,
        120,
        "basic-pitch",
        model_with_short_note(),
        ([], 0, 0),
    )
    record = json.loads((tmp_path / result[0]["notes"]["path"]).read_text())
    assert [n["pitch"] for n in record["notes"]] == expected
