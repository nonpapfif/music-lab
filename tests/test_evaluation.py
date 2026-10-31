from __future__ import annotations

from pathlib import Path
from typing import Any

import mido
import numpy as np
import pytest

from scripts.check_pair import energy_envelope, estimate_lag
from scripts.evaluate_notes import evaluate, score_notes
from scripts.midi_to_notes import read_midi


def note(
    pitch: float = 64, start: float = 0.2, end: float = 0.8, kind: str = "performed"
) -> dict[str, Any]:
    return {"midi_pitch": pitch, "start_seconds": start, "end_seconds": end, "kind": kind}


def test_octave_error_is_not_a_match() -> None:
    assert score_notes([note()], [note(pitch=76)], 0.05, False)["f1"] == 0


def test_duplicate_estimate_is_a_false_positive() -> None:
    result = score_notes([note()], [note(), note()], 0.05, False)
    assert result["precision"] == 0.5
    assert result["recall"] == 1
    assert result["false_positives"] == 1


def test_effect_repeat_cannot_match_performed_note() -> None:
    result = evaluate([note()], [note(kind="effect_repeat")])
    by_kind = result["by_kind_and_onset_tolerance_ms"]
    assert by_kind["performed"]["50"]["onset"]["false_negatives"] == 1
    assert by_kind["effect_repeat"]["50"]["onset"]["false_positives"] == 1
    assert by_kind["effect_pitch"]["50"]["onset"]["f1"] is None


def test_timing_thresholds_and_offsets_are_separate() -> None:
    result = evaluate([note()], [note(start=0.23, end=1.2)])
    metrics = result["by_kind_and_onset_tolerance_ms"]["performed"]
    assert metrics["25"]["onset"]["f1"] == 0
    assert metrics["50"]["onset"]["f1"] == 1
    assert metrics["50"]["onset_offset"]["f1"] == 0


def test_positive_lag_means_wet_is_later() -> None:
    dry = np.zeros(1000)
    dry[200:300] = np.hanning(100)
    wet = np.roll(dry, 37)
    assert estimate_lag(dry, wet)["wet_lag_ms"] == 37
    assert estimate_lag(wet, dry)["wet_lag_ms"] == -37


def test_stereo_phase_inversion_does_not_erase_envelope() -> None:
    signal = np.sin(2 * np.pi * 220 * np.arange(48000) / 48000).astype(np.float32)
    envelope = energy_envelope(np.column_stack((signal, -signal)), 48000)
    assert np.mean(envelope) == pytest.approx(2**-0.5, abs=0.01)


def test_silent_pair_has_no_latency_claim() -> None:
    result = estimate_lag(np.zeros(1000), np.zeros(1000))
    assert result["status"] == "unresolved_low_envelope_variation"


def test_peak_at_search_boundary_stays_unresolved() -> None:
    dry = np.zeros(1000)
    dry[200:300] = np.hanning(100)
    wet = np.roll(dry, 200)
    assert estimate_lag(dry, wet, max_lag_ms=200)["status"] == "unresolved_boundary_peak"


def test_midi_tempo_change_and_zero_velocity_note_off(tmp_path: Path) -> None:
    midi = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.extend(
        [
            mido.MetaMessage("set_tempo", tempo=500000),
            mido.Message("note_on", note=64, velocity=90),
            mido.Message("note_on", note=64, velocity=0, time=480),
            mido.MetaMessage("set_tempo", tempo=1000000),
            mido.Message("note_on", note=67, velocity=90, time=480),
            mido.Message("note_off", note=67, time=240),
        ]
    )
    path = tmp_path / "labels.mid"
    midi.save(path)
    notes = read_midi(path)
    assert notes[0]["end_seconds"] == pytest.approx(0.5)
    assert notes[1]["start_seconds"] == pytest.approx(1.5)
    assert notes[1]["end_seconds"] == pytest.approx(2.0)


def test_midi_bend_is_not_silently_flattened(tmp_path: Path) -> None:
    midi = mido.MidiFile()
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.Message("pitchwheel", pitch=100))
    path = tmp_path / "bend.mid"
    midi.save(path)
    with pytest.raises(ValueError, match="continuous-pitch"):
        read_midi(path)


def test_midi_tracks_preserve_unisons_on_shared_channel(tmp_path: Path) -> None:
    midi = mido.MidiFile(ticks_per_beat=480)
    for _ in range(2):
        track = mido.MidiTrack()
        track.extend(
            [
                mido.Message("note_on", channel=0, note=64, velocity=90),
                mido.Message("note_off", channel=0, note=64, time=480),
            ]
        )
        midi.tracks.append(track)
    path = tmp_path / "unison.mid"
    midi.save(path)
    notes = read_midi(path)
    assert len(notes) == 2
    assert {n["source_midi_track"] for n in notes} == {0, 1}
