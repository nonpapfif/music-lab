"""Bridge the existing Studio synth note model and mir_eval to the Tone experiment."""

import argparse
import importlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any


def write(path: Path, record: dict[str, Any]) -> None:
    with path.open("x") as handle:
        json.dump(record, handle, indent=2, allow_nan=False)


def infer(references: Path, output: Path) -> None:
    # Invoke with the existing Studio interpreter and Studio source on PYTHONPATH.
    model_module = importlib.import_module("acoustic.note_model")
    media = importlib.import_module("acoustic.media")
    identity = importlib.import_module("acoustic.file_identity")
    model = model_module.BasicPitch()
    receipt = json.loads(references.read_text())
    rows = []
    for item in receipt["items"]:
        source = Path(item["reference"])
        if identity.file_sha256(source) != item["sha256"]:
            raise ValueError("Separated reference changed")
        notes = model.predict(media.decode(source), family="synth")
        rows.append(
            {
                "id": item["id"],
                "source_sha256": item["sha256"],
                "notes": [asdict(note) for note in notes],
            }
        )
        print(item["id"], len(notes), flush=True)
    write(
        output,
        {
            "model": {
                "method": "production_basic_pitch_onnx_synth_family",
                "path": str(model.path),
                "sha256": model_module.SHA256,
                "frame_threshold": 0.20,
                "onset_threshold": 0.70,
                "minimum_frames": 10,
            },
            "items": rows,
        },
    )


def score(estimated: Path, output: Path) -> None:
    # Use Studio runtime plus the prior metric environment site-packages (mir_eval).
    metrics = importlib.import_module("research.transcription_gt.metrics")
    receipt = json.loads(estimated.read_text())
    rows = [
        {"id": item["id"], **metrics.score(item["known"], item["notes"])}
        for item in receipt["items"]
    ]
    write(
        output,
        {
            "method": "mir_eval.match_notes",
            "onset_seconds": 0.05,
            "pitch_cents": 50,
            "offset_ratio": 0.2,
            "minimum_offset_seconds": 0.05,
            "items": rows,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage", choices=("infer", "score"), required=True)
    args = parser.parse_args()
    if args.stage == "infer":
        infer(args.input, args.output)
    else:
        score(args.input, args.output)
