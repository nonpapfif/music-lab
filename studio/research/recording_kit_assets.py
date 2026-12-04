"""Generate count-in WAVs and fixed note-only performances from a recording kit specification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import mido
import numpy as np
import pretty_midi
import soundfile as sf

from research.real_guitar_gt import digest
from research.recording_kit import midi_reference

RATE = 48000
Record = dict[str, Any]


def click(path: Path, bpm: float, bars: int, meter: int) -> None:
    """One count-in bar, the excerpt's quarter-note click, then two seconds of silence."""
    beats = (bars + 1) * meter
    audio = np.zeros(round((beats * 60 / bpm + 2) * RATE))
    time = np.arange(round(0.045 * RATE)) / RATE
    for beat in range(beats):
        accent = beat % meter == 0
        wave = np.sin(2 * np.pi * (1400 if accent else 950) * time) * np.exp(-time * 100)
        start = round(beat * 60 / bpm * RATE)
        audio[start : start + len(wave)] = (0.35 if accent else 0.22) * wave
    sf.write(path, audio, RATE, subtype="PCM_16")


def performance(take: Record, path: Path) -> Record:
    bpm = take["bpm"]
    midi = pretty_midi.PrettyMIDI(initial_tempo=bpm, resolution=960)
    instrument = pretty_midi.Instrument(80, name="MiniFreak")
    config = take["performance"]
    receipt: Record = {}
    if config["type"] == "three_gate":
        # Same beat gates and velocity as Tone's synth_tone_eval.performance.
        for start, stop, pitches in ((0.1, 0.5, [48]), (0.7, 1.6, [60]), (1.8, 4.4, [64, 67, 72])):
            for pitch in pitches:
                instrument.notes.append(
                    pretty_midi.Note(
                        velocity=92,
                        pitch=pitch,
                        start=start * 60 / bpm,
                        end=stop * 60 / bpm,
                    )
                )
        receipt["authored"] = "tone/research/synth_tone_eval.py:performance (three-gate)"
    else:
        source = Path(config["source"])
        original = pretty_midi.PrettyMIDI(str(source))
        start, end = config["start_seconds"], config["end_seconds"]
        selected = [i for i in original.instruments if not i.is_drum and i.name == config["track"]]
        if len(selected) != 1:
            raise ValueError(f"Expected exactly one source MIDI track in {source}")
        for note in selected[0].notes:
            if note.pitch < config.get("minimum_pitch", 0):
                continue
            left, right = max(start, note.start), min(end, note.end)
            if right - left > 0.001:
                instrument.notes.append(
                    pretty_midi.Note(
                        velocity=note.velocity,
                        pitch=note.pitch,
                        start=left - start,
                        end=right - start,
                    )
                )
        receipt.update(source=str(source), source_sha256=digest(source), selection=config)
    if not instrument.notes:
        raise ValueError(f"Empty performance: {take['id']}")
    midi.instruments.append(instrument)
    midi.write(str(path))
    # PrettyMIDI emits a program change even for a note-only instrument.
    # Remove it so playback cannot select a different hardware patch.
    file = mido.MidiFile(path)
    for track in file.tracks:
        track[:] = [msg for msg in track if msg.type != "program_change"]
    file.save(path)
    reference = midi_reference(path, bpm, take["bars"] * take["beats_per_bar"])
    return dict(receipt, midi_sha256=digest(path), notes=len(reference))


def build(root: Path) -> None:
    spec = json.loads((root / "kit.json").read_text())
    receipts = []
    for take in spec["takes"]:
        path = root / "clicks" / f"{take['id']}.wav"
        if path.exists():
            raise FileExistsError(path)
        click(path, take["bpm"], take["bars"], take["beats_per_bar"])
        receipt = {"id": take["id"], "click_sha256": digest(path)}
        if take["kind"] == "synth":
            midi = root / "midi" / f"{take['id']}.mid"
            if midi.exists():
                raise FileExistsError(midi)
            receipt.update(performance(take, midi))
        receipts.append(receipt)
    (root / "ASSETS.json").write_text(json.dumps(receipts, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit_folder", type=Path)
    build(parser.parse_args().kit_folder)


if __name__ == "__main__":
    main()
