from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import mido


def read_midi(path: Path) -> list[dict[str, Any]]:
    midi = mido.MidiFile(path)
    if midi.type == 2:
        raise ValueError("Independent MIDI timelines require separate imports")
    events = []
    for track_index, track in enumerate(midi.tracks):
        tick = 0
        for message_index, message in enumerate(track):
            tick += message.time
            events.append((tick, track_index, message_index, message))
    now = 0.0
    previous_tick = 0
    tempo = 500000
    active: dict[tuple[int, int, int], float] = {}
    notes = []
    for tick, track_index, _, message in sorted(events, key=lambda event: event[:3]):
        now += mido.tick2second(tick - previous_tick, midi.ticks_per_beat, tempo)
        previous_tick = tick
        if message.type == "set_tempo":
            tempo = message.tempo
            continue
        if message.type == "pitchwheel" and message.pitch != 0:
            raise ValueError("Nonzero pitch bend requires a continuous-pitch importer")
        if message.type not in ("note_on", "note_off"):
            continue
        key = (track_index, message.channel, message.note)
        if message.type == "note_on" and message.velocity > 0:
            if key in active:
                raise ValueError(f"Overlapping note in one MIDI track and channel: {key}")
            active[key] = now
        else:
            if key not in active:
                raise ValueError(f"Note-off without an active note: {key}")
            start = active.pop(key)
            if now <= start:
                raise ValueError("Nonpositive MIDI note duration")
            notes.append(
                {
                    "start_seconds": start,
                    "end_seconds": now,
                    "midi_pitch": message.note,
                    "kind": "performed",
                    "source_midi_channel": message.channel,
                    "source_midi_track": track_index,
                }
            )
    if active:
        raise ValueError("MIDI contains notes with no note-off")
    return sorted(notes, key=lambda note: (note["start_seconds"], note["midi_pitch"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Import discrete MIDI labels with tempo changes")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    notes = read_midi(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "start_seconds",
                "end_seconds",
                "midi_pitch",
                "kind",
                "source_midi_channel",
                "source_midi_track",
            ],
        )
        writer.writeheader()
        writer.writerows(notes)
    print(f"Imported {len(notes)} source-provided notes: {args.output}")
