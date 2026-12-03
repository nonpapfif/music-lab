from pathlib import Path

import mido
import pytest

from acoustic.note_model import NoteSpan
from acoustic.source_midi import SourceMidiWriter
from acoustic.transcription_instruments import SOURCE_FAMILIES

PROGRAMS = {"guitar": 27, "keys": 0, "synth": 80}


@pytest.mark.parametrize(
    ("alias", "program"),
    [
        (label.replace(" ", "-"), PROGRAMS[family])
        for label, family in SOURCE_FAMILIES.items()
        if family in PROGRAMS
    ],
)
def test_source_midi_pitched_alias_program_and_label(
    alias: str, program: int, tmp_path: Path
) -> None:
    path = tmp_path / "source.mid"
    SourceMidiWriter().write_spans(path, alias, 120, [NoteSpan(64, 0.0, 0.5, 0.9)], 1.0, "raw")
    track = mido.MidiFile(path).tracks[0]
    assert track.name == f"{alias} (raw)"
    assert [msg.program for msg in track if msg.type == "program_change"] == [program]
    assert [
        (msg.type, msg.note, msg.time) for msg in track if msg.type in ("note_on", "note_off")
    ] == [
        ("note_on", 64, 0),
        ("note_off", 64, 960),
    ]
