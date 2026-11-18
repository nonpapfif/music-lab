"""Evaluate supplied-track transcription on the fixed 12 EGSet12 solo performances."""

import argparse
import hashlib
import importlib.util
import json
import math
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from acoustic.analysis import analyze_audio
from acoustic.note_model import MODEL, SHA256
from acoustic.quality import Attack, note_metrics


def read_references(path: Path) -> list[Attack]:
    annotations = json.loads(path.read_text())["annotations"]
    notes = []
    for group in annotations:
        if group["namespace"] != "note_midi":
            continue
        for row in group["data"]:
            pitch, start = row["value"], row["time"]
            if (
                not float(pitch).is_integer()
                or not 0 <= pitch <= 127
                or not math.isfinite(start)
                or start < 0
            ):
                raise ValueError(f"Invalid note in {path}")
            notes.append(Attack(int(pitch), float(start)))
    if not notes:
        raise ValueError(f"No note_midi observations in {path}")
    return notes


def pool(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    reference, estimated, matches = (
        sum(row[key][k] for row in rows) for k in ("reference", "estimated", "matches")
    )
    return {
        "reference": reference,
        "estimated": estimated,
        "matches": matches,
        "precision": round(matches / max(1, estimated), 4),
        "recall": round(matches / max(1, reference), 4),
        "f1": round(2 * matches / max(1, reference + estimated), 4),
    }


def evaluate(data: Path, *, steps_per_beat: int = 2) -> dict[str, Any]:
    started = time.perf_counter()
    if not MODEL.is_file():
        raise FileNotFoundError(
            "Install the verified Basic Pitch model with python -m acoustic.setup_model"
        )
    if importlib.util.find_spec("onnxruntime") is None:
        raise RuntimeError("Install the separation extra to evaluate the Basic Pitch runtime")
    checksums = json.loads(Path(__file__).with_name("egset12_checksums.json").read_text())
    for name, digest in checksums.items():
        with (data / name).open("rb") as stream:
            observed = hashlib.file_digest(stream, "md5").hexdigest()
        if digest != f"md5:{observed}":
            raise ValueError(f"Official EGSet12 checksum mismatch: {name}")
    rows = []
    with TemporaryDirectory(prefix="egset12-analysis-") as temp:
        for i in range(1, 13):
            name = f"{i:02d}"
            wav = data / f"{name}.wav"
            begin = time.perf_counter()
            doc = analyze_audio(
                wav, Path(temp) / name, stems={"guitar": wav}, steps_per_beat=steps_per_beat
            )
            track = doc["tracks"][0]
            raw = [Attack(note["pitch"], note["start"]) for note in track["model_notes"]]
            quantized = [
                Attack(n, e["start"])
                for e in track["events"]
                for n in e["pitches"]
                if n not in e["continued"]
            ]
            truth = read_references(data / f"{name}.jams")
            rows.append(
                {
                    "track": name,
                    "duration_seconds": doc["duration_seconds"],
                    "tempo_bpm": doc["tempo"],
                    "first_downbeat": doc["first_downbeat"]["seconds"],
                    "raw": note_metrics(truth, raw, 0.08),
                    "quantized": note_metrics(truth, quantized, 0.08),
                    "runtime_seconds": round(time.perf_counter() - begin, 3),
                }
            )
    return {
        "dataset": "EGSet12",
        "steps_per_beat": steps_per_beat,
        "record": "https://zenodo.org/records/11406378",
        "verified_input_files": len(checksums),
        "model_sha256": SHA256,
        "tolerance_ms": 80,
        "method": "Solo recording provided as guitar stem. Automatic tempo and first downbeat. Each annotated string note counts once. Maximum-cardinality exact-pitch onset matching; minimize timing error among ties.",
        "tracks": rows,
        "micro": {"raw": pool(rows, "raw"), "quantized": pool(rows, "quantized")},
        "runtime_seconds": round(time.perf_counter() - started, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps-per-beat", type=int, choices=(1, 2, 4), default=2)
    args = parser.parse_args()
    result = evaluate(args.data_dir, steps_per_beat=args.steps_per_beat)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["micro"], indent=2))


if __name__ == "__main__":
    main()
