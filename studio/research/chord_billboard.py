"""Evaluate the frozen decoder on official Billboard chroma (not waveform inference)."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from acoustic.chord_estimation import (
    ChordFrames,
    ChordSettings,
    aggregate,
    decode_chords,
    model_logits,
    normalize,
    rotated_features,
)
from research.chord_accuracy import LABELS, Record, digest, metrics, write


def manifest(root: Path, index: Path, count: int) -> list[Record]:
    # The publisher's sample has duplicate chart slots. Keep one ID per
    # artist/title, then choose by a stable hash unrelated to chord difficulty.
    unique: dict[tuple[str, str], Record] = {}
    with index.open(newline="") as stream:
        for entry in csv.DictReader(stream):
            folder = root / f"{int(entry['id']):04d}"
            features, labels = folder / "bothchroma.csv", folder / "full.lab"
            if not features.is_file() or not labels.is_file():
                continue
            key = (entry["artist"], entry["title"])
            unique.setdefault(
                key,
                {
                    "id": folder.name,
                    "audio_features": str(features),
                    "annotation": str(labels),
                    "title": entry["title"],
                    "artist": entry["artist"],
                },
            )
    ordered = sorted(unique.values(), key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())
    for row in ordered[:count]:
        row["feature_sha256"] = digest(Path(row["audio_features"]))
        row["annotation_sha256"] = digest(Path(row["annotation"]))
    return ordered[:count]


def run(item: Record, settings: ChordSettings, weights: np.ndarray, model_weight: float) -> Record:
    reference: list[list[Any]] = []
    for line in Path(item["annotation"]).read_text().splitlines():
        if not line.strip():
            continue
        start, end, label = line.split(maxsplit=2)
        a, b = float(start), float(end)
        if reference and abs(reference[-1][1] - a) < 1e-8:
            # The published interpolated boundaries differ by floating-point
            # roundoff. Keep one exact shared boundary for mir_eval.
            reference[-1][1] = a
        reference.append([a, b, label])
    data = np.loadtxt(item["audio_features"], delimiter=",", usecols=range(1, 26))
    # Official bothchroma bin names: A..Ab bass, then A..Ab treble.
    low = np.roll(data[:, 1:13], -3, axis=1)
    treble = np.roll(data[:, 13:25], -3, axis=1)
    frames = ChordFrames(
        data[:, 0], normalize(treble), normalize(low), (treble.sum(axis=1) > 0).astype(float)
    )
    duration = reference[-1][1]
    boundaries = np.r_[np.arange(0, duration, 0.25), duration]
    chroma, bass, strength = aggregate(frames, boundaries)
    # No raw audio means no Studio key estimator, no score grid and no
    # spectral support veto. This is a transport diagnostic only.
    learned = model_weight * model_logits(rotated_features(chroma, bass), weights)
    path = decode_chords(chroma, bass, strength, None, settings, learned)
    estimate: list[list[Any]] = []
    for i, state in enumerate(path):
        label = LABELS[state]
        if estimate and estimate[-1][2] == label:
            estimate[-1][1] = float(boundaries[i + 1])
        else:
            estimate.append([float(boundaries[i]), float(boundaries[i + 1]), label])
    return {"id": item["id"], "scores": metrics(reference, estimate)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("index", type=Path)
    parser.add_argument("selection", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    selected = manifest(args.root, args.index, 100)
    write(args.output / "manifest.json", selected)
    config = json.loads((args.selection / "selection.json").read_text())
    weights = np.asarray(json.loads((args.selection / "weights.json").read_text()))
    rows = [
        run(item, ChordSettings(**config["settings"]), weights, config["model_weight"])
        for item in selected
    ]
    write(args.output / "rows.json", rows)
    summary = {}
    for key in ("root", "majmin", "sevenths", "seg"):
        values = [r["scores"][key] for r in rows if r["scores"][key] is not None]
        summary[key] = {
            "n": len(values),
            "mean": float(np.mean(values)),
            "sd": float(np.std(values)),
        }
    write(args.output / "summary.json", summary)


if __name__ == "__main__":
    main()
