"""Check complete-note selection and sample-clock preservation for synth matching."""

import json
from pathlib import Path

import mido
import numpy as np
import soundfile as sf

from song_synth_reference import excerpt


def test_aligned_excerpt(tmp_path: Path) -> None:
    source = tmp_path / "synth.flac"
    audio = np.sin(np.arange(4 * 44100) * (2 * np.pi * 220 / 44100)) * 0.2
    sf.write(source, np.column_stack((audio, audio)), 44100)
    original = source.read_bytes()
    notes = tmp_path / "synth.notes.json"
    notes.write_text(
        json.dumps(
            {
                "layer_id": "synth",
                "coordinate_system": "prepared-audio-seconds",
                "notes": [
                    {"pitch": 60, "start_seconds": 0.5, "end_seconds": 1.5, "score": 0.8},
                    {"pitch": 64, "start_seconds": 2.0, "end_seconds": 3.5, "score": 0.9},
                    {"pitch": 67, "start_seconds": 3.1, "end_seconds": 3.9, "score": 0.7},
                    {"pitch": 65, "start_seconds": 1.25, "end_seconds": 2.5, "score": 0.9},
                    {"pitch": 69, "start_seconds": 2.5, "end_seconds": 2.95, "score": 0.9},
                ],
            }
        )
    )
    output = tmp_path / "excerpt"
    excerpt(source, notes, output, 1, 2)
    actual, rate = sf.read(output / "reference.wav")
    whole, _ = sf.read(source)
    assert rate == 44100
    assert actual.shape == (88200, 2)
    np.testing.assert_array_equal(actual, whole[44100:132300])
    elapsed = 0.0
    events = []
    for event in mido.MidiFile(output / "performance.mid"):
        elapsed += event.time
        if not event.is_meta and event.type in ("note_on", "note_off"):
            events.append((elapsed, event.type, event.note))
    assert events == [
        (0.25, "note_on", 65),
        (1.5, "note_off", 65),
    ]
    assert elapsed == 2.0
    assert source.read_bytes() == original


def test_synth_family_layer_names(tmp_path: Path) -> None:
    source = tmp_path / "synth.flac"
    audio = np.sin(np.arange(4 * 44100) * (2 * np.pi * 220 / 44100)) * 0.2
    sf.write(source, np.column_stack((audio, audio)), 44100)
    for index, name in enumerate(["synth-pad-2", "synthesizer", "synth-lead"]):
        notes = tmp_path / f"{index}.notes.json"
        notes.write_text(
            json.dumps(
                {
                    "layer_id": name,
                    "coordinate_system": "prepared-audio-seconds",
                    "notes": [
                        {"pitch": 60, "start_seconds": 0.5, "end_seconds": 1.5, "score": 0.8}
                    ],
                }
            )
        )
        excerpt(source, notes, tmp_path / f"out{index}", 0, 2)
        assert (tmp_path / f"out{index}" / "reference.wav").is_file()
