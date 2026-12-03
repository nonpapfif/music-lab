"""Model-free residual and family-aware note evaluation regression tests."""

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from acoustic.features import RATE
from acoustic.nonband import pitch_support, residual_notes
from acoustic.note_model import OUTPUT_FRAMES, BasicPitch, NoteSpan


def test_residual_decoder_sustains_weak_frames_and_rejects_short_events() -> None:
    model = object.__new__(BasicPitch)
    activity = np.zeros((1, OUTPUT_FRAMES, 88), dtype=np.float32)
    attacks = np.zeros_like(activity)
    model.session = Mock(run=Mock(return_value=(activity, attacks)))
    # Weak sustained pitch plus a strong transient lasting less than 15 frames.
    activity[0, 16:36, 40] = 0.22
    activity[0, 16:25, 50] = 0.8
    attacks[0, 16, (40, 50)] = 0.8
    audio = np.zeros(RATE)
    assert [n.pitch for n in model.predict(audio)] == [71]
    assert [n.pitch for n in model.predict(audio, family="other")] == [61]
    assert [n.pitch for n in model.predict(audio, family="keys")] == [71]


def test_residual_gate_preserves_distinct_pitch_and_rejects_dominant_core_bleed() -> None:
    t = np.arange(RATE) / RATE
    guitar = np.sin(2 * np.pi * 440 * t)
    pad = 0.04 * guitar + 0.2 * np.sin(2 * np.pi * 261.625565 * t)
    notes = [NoteSpan(69, 0.2, 0.8, 0.9), NoteSpan(60, 0.2, 0.8, 0.8)]
    assert pitch_support(guitar, notes[0]) > 8 * pitch_support(pad, notes[0])
    assert residual_notes(notes, pad, [guitar]) == notes[1:]
    assert residual_notes(notes, pad, []) == notes
    loud_pad = pad + 0.2 * guitar
    assert residual_notes(notes, loud_pad, [guitar]) == notes


def test_analyzer_does_not_turn_quiet_core_bleed_into_residual_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import soundfile as sf

    from acoustic import analyzer

    model = object.__new__(BasicPitch)
    activity = np.zeros((1, OUTPUT_FRAMES, 88), dtype=np.float32)
    attacks = np.zeros_like(activity)
    activity[0, 20:60, 48] = 0.9
    attacks[0, 20, 48] = 0.9
    model.session = Mock(run=Mock(return_value=(activity, attacks)))
    checkpoint = tmp_path / "nmp.onnx"
    checkpoint.touch()
    monkeypatch.setattr(analyzer, "MODEL", checkpoint)
    monkeypatch.setattr(analyzer, "BasicPitch", Mock(return_value=model))

    t = np.arange(RATE) / RATE
    guitar = 0.2 * np.sin(2 * np.pi * 440 * t)
    mix_path = tmp_path / "mix.wav"
    guitar_path = tmp_path / "guitar.wav"
    residual_path = tmp_path / "other.wav"
    sf.write(guitar_path, guitar, RATE)
    sf.write(residual_path, guitar * 0.03, RATE)
    sf.write(mix_path, guitar * 1.03, RATE)
    result = analyzer.AudioAnalyzer().analyze(
        mix_path,
        tmp_path / "out",
        stems={"other": residual_path, "guitar": guitar_path},
        bpm=120,
        first_downbeat=0,
        backend="auto",
    )
    tracks = {r["name"]: r for r in result["tracks"]}
    assert tracks["other"]["model_notes"] == []
    assert [n["pitch"] for n in tracks["guitar"]["model_notes"]] == [69]
    assert all(not any(p["cells"] or []) for p in result["phrases"] if p["instrument"] == "other")
