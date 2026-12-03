"""Create an original guitar MIDI fixture and synthesize the written notes to FLAC."""

import argparse
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf

from acoustic.features import RATE
from acoustic.note_model import NoteSpan
from acoustic.source_midi import SourceMidiWriter
from arrangement.score.playback import tone


def create_fixture(output: Path) -> tuple[Path, Path, list[NoteSpan]]:
    output.mkdir(parents=True, exist_ok=True)
    # An ordinary repeated open A minor chord, then a repeated sixteenth-note line.
    notes = [
        NoteSpan(pitch, step * 0.3, step * 0.3 + 0.22, 1.0)
        for step in range(8)
        for pitch in (45, 52, 57, 60, 64)
    ] + [NoteSpan(57, 2.4 + step * 0.15, 2.4 + step * 0.15 + 0.11, 1.0) for step in range(16)]
    midi_path, audio_path = output / "reference.mid", output / "guitar.flac"
    SourceMidiWriter().write_spans(midi_path, "guitar", 100, notes, 4.8, "written_fixture")
    midi = pretty_midi.PrettyMIDI(str(midi_path))
    spans = [
        NoteSpan(note.pitch, note.start, note.end, 1.0)
        for instrument in midi.instruments
        for note in instrument.notes
    ]
    audio = np.zeros(round(RATE * 4.8))
    for note in spans:
        start, end = round(note.start * RATE), round(note.end * RATE)
        audio[start:end] += tone(note.pitch, end - start, "guitar")
    sf.write(audio_path, audio * (0.8 / float(np.max(np.abs(audio)))), RATE)
    return midi_path, audio_path, spans


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    create_fixture(args.output)


if __name__ == "__main__":
    main()
