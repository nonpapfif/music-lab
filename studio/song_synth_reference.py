"""Extract one aligned synth-reference window from raw transcription candidates."""

import argparse
import json
import re
import subprocess
from pathlib import Path

from acoustic.note_model import NoteSpan
from acoustic.source_midi import SourceMidiWriter

SYNTH_LABELS = {"synth", "synthesizer", "synthesiser", "synth lead", "synth pad"}


def is_synth_layer(layer_id: str) -> bool:
    label = re.sub(r" \d+$", "", " ".join(re.split(r"[-_\s]+", layer_id.lower())).strip())
    return label in SYNTH_LABELS


def excerpt(
    stem: Path, notes: Path, output: Path, start: int, length: int, trailing_seconds: float = 0.1
) -> None:
    if start < 0 or length < 1:
        raise ValueError("Use a nonnegative start and positive whole-second length")
    if not 0 < trailing_seconds < length:
        raise ValueError("A positive trailing reference window is required")
    end = start + length
    recording = json.loads(notes.read_text())
    if (
        not is_synth_layer(recording["layer_id"])
        or recording["coordinate_system"] != "prepared-audio-seconds"
    ):
        raise ValueError("An aligned synth note candidate file is required")
    overlapping = [
        note
        for note in recording["notes"]
        if note["start_seconds"] < end and note["end_seconds"] > start
    ]
    spans = [
        NoteSpan(
            note["pitch"],
            note["start_seconds"] - start,
            note["end_seconds"] - start,
            note["score"],
        )
        for note in overlapping
        if start <= note["start_seconds"] < note["end_seconds"] <= end - trailing_seconds
    ]
    if not spans:
        raise ValueError("No note candidates in the selected excerpt")
    output.mkdir()
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-n",
            "-i",
            str(stem),
            "-af",
            f"atrim=start_sample={start * 44100}:end_sample={end * 44100}",
            "-c:a",
            "pcm_f32le",
            str(output / "reference.wav"),
        ],
        check=True,
    )
    # 120 BPM encodes elapsed time; it does not assert this is the song tempo.
    SourceMidiWriter().write_spans(
        output / "performance.mid", "synth", 120.0, spans, length, "excerpt_raw_model_spans"
    )
    print(
        json.dumps(
            {
                "source_stem": str(stem),
                "source_notes": str(notes),
                "coordinate_system": "prepared-audio-seconds",
                "start": start,
                "end": end,
                "note_count": len(spans),
                "excluded_boundary_note_count": len(overlapping) - len(spans),
                "reference_trailing_seconds": trailing_seconds,
                "midi_tempo": 120,
                "tempo_basis": "fixed-time-encoding",
            }
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stem", type=Path)
    parser.add_argument("notes", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--trailing-seconds", type=float, default=0.1)
    args = parser.parse_args()
    try:
        excerpt(args.stem, args.notes, args.output, args.start, args.length, args.trailing_seconds)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
