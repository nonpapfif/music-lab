"""String-channel parsing and paired independent-evaluation checks."""

import json
from pathlib import Path

import mido
import pytest

from research.tab_strings_independent import jams_notes, midi_string_notes, paired, prepare_item


def test_named_midi_tracks_preserve_string_identity(tmp_path: Path) -> None:
    midi = mido.MidiFile(ticks_per_beat=480)
    meta = midi.add_track("Tempo")
    meta.append(mido.MetaMessage("set_tempo", tempo=500_000))
    high = midi.add_track("e")
    high.append(mido.Message("note_on", channel=0, note=64, velocity=50, time=480))
    high.append(mido.Message("note_off", channel=0, note=64, velocity=0, time=480))
    b = midi.add_track("B")
    b.append(mido.Message("note_on", channel=1, note=64, velocity=50, time=480))
    b.append(mido.Message("note_off", channel=1, note=64, velocity=0, time=480))
    path = tmp_path / "notes.mid"
    midi.save(path)
    notes = midi_string_notes(path)
    assert sorted((n["pitch"], n["string"], n["fret"]) for n in notes) == [(64, 1, 0), (64, 2, 5)]
    assert all(n["start"] == 0.5 and n["end"] == 1.0 for n in notes)


def test_jams_standard_tuning_and_invalid_label_accounting(tmp_path: Path) -> None:
    label = tmp_path / "notes.jams"
    label.write_text(
        json.dumps(
            {
                "annotations": [
                    {
                        "namespace": "note_midi",
                        "annotation_metadata": {"data_source": "4"},
                        "data": [
                            {"value": 64, "time": 0.5, "duration": 1.0},
                            {"value": 58, "time": 2.0, "duration": 0.5},
                        ],
                    }
                ]
            }
        )
    )
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"fixture")
    assert jams_notes(label)[0]["string"] == 2
    assert jams_notes(label)[0]["fret"] == 5
    item = prepare_item("fixture", "fake", "player", "piece", audio, label, "https://example.com")
    assert len(item["reference"]) == 1
    assert item["excluded_nonstandard_or_empty"] == 1


def test_composition_cluster_keeps_repeated_content_together() -> None:
    rows = []
    for player, piece, base, final in [
        ("p1", "a", 0.2, 0.4),
        ("p2", "a", 0.3, 0.5),
        ("p1", "b", 0.4, 0.5),
        ("p2", "b", 0.5, 0.6),
    ]:
        rows.append(
            {
                "player": player,
                "piece": piece,
                "cohort": "fake",
                "band-live": {
                    "master": {"conditional_exact": base},
                    "final": {"conditional_exact": final},
                },
            }
        )
    summary = paired(rows, "band-live", "conditional_exact")
    assert summary["n"] == 4 and summary["clusters"] == 2
    assert summary["delta"] == pytest.approx(0.15)
    assert summary["composition_ci95"][0] > 0
