"""Reproduce round-two contour features from the frozen raw-note candidates."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from acoustic.features import RATE
from acoustic.file_identity import file_sha256
from acoustic.guitar_motion import motions, step_features
from acoustic.note_model import BasicPitch, NoteSpan
from acoustic.transcription_media import decode

Record = dict[str, Any]


def extract(source: Record) -> Record:
    x = decode(Path(source["audio"]))
    notes = [NoteSpan(**n) for n in source["raw_notes"]]
    return {
        **{k: v for k, v in source.items() if k != "candidates"},
        "motion": [asdict(m) for m in motions(x, notes)],
    }


def extract_oslo(input_dir: Path, output: Path, players: set[str]) -> None:
    model = BasicPitch()
    output.mkdir(parents=True, exist_ok=True)
    for audio in sorted(input_dir.glob("*.flac")):
        player, task = audio.stem.split("__")
        if player not in players:
            continue
        label = audio.with_suffix(".npz")
        if not label.is_file():
            continue
        path = output / (audio.stem + ".json")
        if path.exists():
            continue
        x = decode(audio)
        with np.load(label) as z:
            beats = z["beats_s"].tolist()
        notes = model.predict(x, family="guitar")
        item = {
            "id": audio.stem,
            "player": player,
            "task": task,
            "audio": str(audio),
            "audio_sha256": file_sha256(audio),
            "label": str(label),
            "label_sha256": file_sha256(label),
            "seconds": len(x) / RATE,
            "beats": beats,
            "raw_notes": [asdict(n) for n in notes],
            "motion": [asdict(m) for m in motions(x, notes)],
        }
        path.write_text(json.dumps(item, allow_nan=False) + "\n")
        print(item["id"], len(notes), len(item["motion"]), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--oslo-players", nargs="+")
    parser.add_argument("--step-only", action="store_true")
    parser.add_argument("--motion-times-only", action="store_true")
    args = parser.parse_args()
    if args.oslo_players:
        extract_oslo(args.input, args.output, set(args.oslo_players))
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        for path in sorted(args.input.glob("*.json")):
            out = args.output / path.name
            if out.exists():
                continue
            source = json.loads(path.read_text())
            if args.motion_times_only:
                x = decode(Path(source["audio"]))
                notes = [NoteSpan(**n) for n in source["raw_notes"]]
                selected = {
                    NoteSpan(**r["note"]) for r in source["motion"] if r["values"]["range"] >= 0.6
                }
                rows = {m.note: m.values for m in motions(x, notes, selected)}
                for r in source["motion"]:
                    n = NoteSpan(**r["note"])
                    if n in rows:
                        r["values"].update(
                            {k: rows[n][k] for k in ("rise_time", "fall_time", "crossing")}
                        )
                result = source
            elif args.step_only:
                x = decode(Path(source["audio"]))
                for row in source["motion"]:
                    f = row["values"]
                    gap = int(f["previous_gap"])
                    if 1 <= abs(gap) <= 4 and abs(f["previous_end_gap"]) <= 0.10:
                        f.update(step_features(x, NoteSpan(**row["note"]), gap))
                result = source
            else:
                result = extract(source)
            out.write_text(json.dumps(result, allow_nan=False) + "\n")
            print(path.stem, len(result["motion"]), flush=True)


if __name__ == "__main__":
    main()
