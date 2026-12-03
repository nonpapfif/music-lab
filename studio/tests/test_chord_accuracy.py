from pathlib import Path

import numpy as np
import pytest


def test_duration_weighted_chords_and_out_of_gamut() -> None:
    pytest.importorskip("mir_eval")
    from research.chord_accuracy import metrics, symbol_label

    result = metrics(
        [[0, 1, "C:maj7"], [1, 3, "D:min"], [3, 4, "X"]],
        [[0, 1, "C:maj"], [1, 4, "D:min"]],
    )
    assert result["root"] == pytest.approx(1)
    assert result["majmin"] == pytest.approx(1)
    assert result["sevenths"] == pytest.approx(2 / 3)
    assert result["sevenths_seconds"] == pytest.approx(3)
    assert symbol_label("Gbmaj7/Bb") == "Gb:maj7/3"


def test_exact_midi_chord_intervals_and_verified_audio_offset(tmp_path: Path) -> None:
    pytest.importorskip("mir_eval")
    import pretty_midi

    from acoustic.features import RATE
    from research.chord_datasets import align_excerpt, midi_chords

    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(0)
    for pitch in (60, 64, 67, 71):
        instrument.notes.append(pretty_midi.Note(100, pitch, 1, 2))
    instrument.notes.append(pretty_midi.Note(100, 65, 2, 3))
    midi.instruments.append(instrument)
    path = tmp_path / "ref.mid"
    midi.write(str(path))
    assert midi_chords(path, 0.5, 3) == [
        [0, 0.5, "N"],
        [0.5, 1.5, "C:maj7"],
        [1.5, 2.5, "X"],
        [2.5, 3.0, "N"],
    ]
    generator = np.random.default_rng(5)
    audio = generator.normal(size=RATE * 3)
    start = RATE // 5 * 5
    offset, corr = align_excerpt(audio, audio[start : start + RATE])
    assert offset == pytest.approx(start / RATE, abs=5 / RATE)
    assert corr > 0.99
