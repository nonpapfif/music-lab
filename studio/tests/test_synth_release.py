from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from scipy import signal

from acoustic.features import RATE
from acoustic.note_model import MARGIN, OUTPUT_FRAMES, BasicPitch, NoteSpan
from acoustic.note_release import (
    ENVELOPE_HOP,
    ENVELOPE_WINDOW,
    FFT_SIZE,
    merge_weak_reentries,
    pitch_envelopes,
    track_releases,
)


def test_merge_only_weak_same_pitch_reentries() -> None:
    step = 0.01
    attacks = np.zeros((200, 88))
    attacks[110, 60 - 21] = 0.8
    notes = [
        NoteSpan(60, 0.0, 0.5, 0.9),
        NoteSpan(64, 0.2, 0.7, 0.8),
        NoteSpan(60, 0.58, 1.06, 0.8),
        NoteSpan(60, 1.1, 1.4, 0.7),
    ]
    assert merge_weak_reentries(notes, attacks, step) == [
        NoteSpan(60, 0.0, 1.06, 0.9),
        notes[1],
        notes[3],
    ]


def test_release_tracking_follows_energy_and_model_support() -> None:
    step = ENVELOPE_HOP / RATE
    activity = np.ones((300, 88))
    energy = np.zeros(300)
    energy[:40] = 1
    energy[40:60] = 0.3
    energy[100:180] = 1
    activity[145:, 39] = 0
    notes = [
        NoteSpan(60, 0, 60 * step, 0.9),
        NoteSpan(60, 100 * step, 130 * step, 0.8),
        NoteSpan(60, 160 * step, 200 * step, 0.8),
    ]
    got = track_releases(notes, activity, {60: energy}, step, 300 * step)
    assert got[0].end == pytest.approx(40 * step)
    assert got[1].end == pytest.approx(145 * step)
    assert got[2].end == pytest.approx(180 * step)
    assert [(n.start, n.pitch, n.score) for n in got] == [
        (n.start, n.pitch, n.score) for n in notes
    ]


def test_release_never_crosses_next_attack_or_recording_end() -> None:
    step = ENVELOPE_HOP / RATE
    activity = np.ones((300, 88))
    energy = np.ones(300)
    notes = [
        NoteSpan(60, 0, 20 * step, 1),
        NoteSpan(60, 30 * step, 60 * step, 1),
    ]
    got = track_releases(notes, activity, {60: energy}, step, 65 * step)
    assert got[0].end == 30 * step
    assert got[1].end == 65 * step


def test_batched_envelope_matches_whole_stft() -> None:
    x = np.sin(2 * np.pi * 440 * np.arange(RATE * 2 + 1) / RATE)
    _, _, z = signal.stft(
        x,
        fs=RATE,
        nperseg=ENVELOPE_WINDOW,
        noverlap=ENVELOPE_WINDOW - ENVELOPE_HOP,
        nfft=FFT_SIZE,
    )
    f = np.arange(FFT_SIZE // 2 + 1) * RATE / FFT_SIZE
    indices = np.flatnonzero(
        np.any([np.abs(f - p) <= max(12, p * 0.035) for p in (440, 880, 1320)], axis=0)
    )
    expected = np.max(np.abs(z)[indices], axis=0)
    assert pitch_envelopes(x, {69})[69] == pytest.approx(expected, abs=1e-12)


def test_basic_pitch_calls_release_refiner_only_for_synth(monkeypatch: pytest.MonkeyPatch) -> None:
    from acoustic import note_release

    model = object.__new__(BasicPitch)
    activity = np.zeros((1, OUTPUT_FRAMES, 88), dtype=np.float32)
    attacks = np.zeros_like(activity)
    activity[0, MARGIN + 1 : MARGIN + 20, 39] = 0.8
    attacks[0, MARGIN + 1, 39] = 0.8
    model.session = Mock(run=Mock(return_value=(activity, attacks)))
    calls: list[tuple[Any, ...]] = []

    def refine(*args: Any) -> list[NoteSpan]:
        calls.append(args)
        return list(args[1])

    monkeypatch.setattr(note_release, "refine_synth_releases", refine)
    x = np.zeros(RATE)
    for family in (None, "guitar", "keys", "other", "bass"):
        model.predict(x, family=family)
    assert not calls
    model.predict(x, family="synth")
    assert len(calls) == 1


def test_refined_held_note_crosses_bar_without_retrigger() -> None:
    from acoustic.source_midi import SourceMidiWriter
    from acoustic.transcription import GridTranscriber

    model = object.__new__(BasicPitch)
    activity = np.zeros((1, OUTPUT_FRAMES, 88), dtype=np.float32)
    attacks = np.zeros_like(activity)
    pitch = 60
    k = pitch - 21
    activity[0, MARGIN + 10 : MARGIN + 40, k] = 0.8
    activity[0, MARGIN + 47 : MARGIN + 90, k] = 0.65
    activity[0, MARGIN + 90 : MARGIN + 108, k] = 0.17
    attacks[0, MARGIN + 10, k] = 0.8
    model.session = Mock(run=Mock(return_value=(activity, attacks)))
    times = np.arange(round(1.5 * RATE)) / RATE
    tone = np.sin(2 * np.pi * (440 * 2 ** ((pitch - 69) / 12)) * times)
    tone *= (times >= 0.10) & (times < 1.20)
    timeline = [
        {
            "bar": 1,
            "start": 0.0,
            "end": 1.0,
            "beats": [0.0, 0.5],
            "cell_starts": [i / 8 for i in range(8)],
        },
        {
            "bar": 2,
            "start": 1.0,
            "end": 1.5,
            "beats": [1.0],
            "cell_starts": [1.0 + i / 8 for i in range(4)],
        },
    ]
    result = GridTranscriber(model).transcribe("synth", "user_supplied", tone, timeline, 2, 4)
    notes = result["model_notes"]
    assert len(notes) == 1
    assert notes[0]["end"] == pytest.approx(1.20, abs=0.04)
    spans = SourceMidiWriter.quantized_spans(result["events"])
    assert len(spans) == 1
    assert spans[0].pitch == pitch
    assert spans[0].start == 0.125
    assert spans[0].end == 1.25
    assert result["phrases"][1]["continuations"][0] == [pitch]
