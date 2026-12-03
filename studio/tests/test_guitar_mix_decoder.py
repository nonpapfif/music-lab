from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from acoustic.file_identity import file_sha256
from acoustic.guitar_mix_decoder import decode_guitar_mix
from acoustic.note_model import MARGIN, OUTPUT_FRAMES, BasicPitch
from acoustic.transcription import GridTranscriber
from acoustic.transcription_instruments import SW_FIXED_SHA256
from audio_transcription import inspect_stems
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


def test_mixed_admission_is_captured_before_live_release_refinement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from acoustic import note_release
    from acoustic.note_model import NoteSpan

    model = object.__new__(BasicPitch)
    activity = np.zeros((80, 88))
    attacks = np.zeros_like(activity)
    activity[10:15, 19] = 0.7
    attacks[10, 19] = 0.9
    alternate = activity.copy()
    alternate[15:35, 19] = 0.3
    infer = Mock(side_effect=[(activity, attacks, 256.0), (alternate, attacks, 256.0)])
    model._activations = infer  # type: ignore[method-assign]
    monkeypatch.setattr(note_release, "guitar_release_input", lambda x: x.copy())
    admitted: list[NoteSpan] = []
    result = model.predict(
        np.zeros(22050), family="guitar", guitar_from_mix=True, guitar_baseline=admitted
    )
    assert infer.call_count == 2
    assert len(admitted) == len(result) == 1
    assert admitted[0].pitch == result[0].pitch == 40
    assert admitted[0].start == result[0].start
    assert admitted[0].end < result[0].end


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


@pytest.mark.parametrize("verified", [False, True])
def test_analyzer_routes_only_verified_separation_to_guitar_decoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verified: bool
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
    for stem in ("mix", "guitar", "bass"):
        path = tmp_path / f"{stem}.flac"
        wave = tone * (2 if stem == "mix" else 1)
        sf.write(path, np.column_stack((wave, wave)), 44100)
        paths[stem] = path
    provenance = {
        "model": {"id": "bs-roformer-sw-fixed-installed", "sha256": SW_FIXED_SHA256},
        "source_audio_sha256": file_sha256(paths["mix"]),
        "stems": {"guitar": {"sha256": file_sha256(paths["guitar"])}},
    }
    source = analyzer.AudioAnalyzer().analyze(
        paths["mix"],
        tmp_path / "analysis",
        bpm=120,
        first_downbeat=0,
        backend="auto",
        stems={name: paths[name] for name in ("guitar", "bass")},
        guitar_mix_provenance=provenance if verified else None,
    )
    tracks = {track["name"]: track for track in source["tracks"]}
    assert [note["pitch"] for note in tracks["guitar"]["model_notes"]] == ([40] if verified else [])
    assert tracks["bass"]["model_notes"] == []


@pytest.mark.parametrize(
    ("companions", "model_id", "model_hash", "expected"),
    [
        (["bass"], "multitrack-import", "", []),
        (["drums"], "htdemucs_6s", SW_FIXED_SHA256, []),
        (["rhythm-guitar"], "generated-fixture", "", []),
        ([], "guitar-bsroformer", SW_FIXED_SHA256, [40]),
        (["bass"], "bs-roformer-sw-fixed-installed", SW_FIXED_SHA256, [40]),
        (["bass"], "bs-roformer-sw-fixed-installed", "0" * 64, []),
        ([], "isolated", "", []),
    ],
)
def test_raw_guitar_context_does_not_require_selecting_companion(
    tmp_path: Path, companions: list[str], model_id: str, model_hash: str, expected: list[int]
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
            "model": {"id": model_id, "sha256": model_hash},
            "source_audio_sha256": "1" * 64,
            "stems": {
                name: {"path": path, "sha256": file_sha256(Path(path))}
                for name, path in paths.items()
            },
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


@pytest.mark.parametrize("companions", [[], ["bass"]])
def test_studio_cli_imports_verified_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    companions: list[str],
) -> None:
    from acoustic import analyzer
    from studio import main

    model = model_with_short_note()
    checkpoint = tmp_path / "nmp.onnx"
    checkpoint.touch()
    monkeypatch.setattr(analyzer, "MODEL", checkpoint)
    monkeypatch.setattr(analyzer, "BasicPitch", Mock(return_value=model))
    monkeypatch.setattr(analyzer, "add_string_evidence", Mock())
    mix = tmp_path / "mix.flac"
    sf.write(mix, np.zeros((44100, 2)), 44100)
    stems = {}
    for name in ["lead-guitar-1", *companions]:
        path = tmp_path / f"{name}.flac"
        sf.write(path, np.full((44100, 2), 0.01), 44100)
        stems[name] = {"path": path.name, "sha256": file_sha256(path)}
    identity = {
        "recording_id": file_sha256(mix),
        "source_audio_sha256": file_sha256(mix),
        "timeline_revision": "a" * 64,
    }
    layers = tmp_path / "layers.json"
    layers.write_text(
        json.dumps(
            {
                **identity,
                "coordinate_system": "prepared-audio-seconds",
                "layers": [{"layer_id": name} for name in stems],
            }
        )
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                **identity,
                "schema_version": 1,
                "sample_rate": 44100,
                "channels": 2,
                "frames": 44100,
                "model": {"id": "guitar-bsroformer", "sha256": SW_FIXED_SHA256},
                "stems": stems,
                "layer_map": {"path": layers.name, "sha256": file_sha256(layers)},
            }
        )
    )
    assert inspect_stems(manifest)["stem_paths"]["lead-guitar-1"]
    assert (
        main(
            [
                "run",
                str(mix),
                str(tmp_path / "library"),
                "--backend",
                "auto",
                "--bpm",
                "120",
                "--first-downbeat",
                "0",
                "--stem-bundle",
                str(manifest),
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    source = json.loads(Path(result["source"]).read_text())
    track = next(t for t in source["tracks"] if t["name"] == "lead-guitar-1")
    assert [note["pitch"] for note in track["model_notes"]] == [40]
