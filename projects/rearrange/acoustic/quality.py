"""Reproducible known-answer audio fixture and end-to-end metrics."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np

from .analyzer import AudioAnalyzer
from .note_model import MODEL
from .quality_fixture import Attack, compose, note_metrics


def measure(doc: dict[str, Any], truth: list[Attack], beats: list[float]) -> dict[str, Any]:
    attacks: set[tuple[float, int]] = set()
    raw: list[Attack] = []
    for track in doc["tracks"]:
        if track["name"] == "drums":
            continue
        raw.extend(Attack(n["pitch"], n["start"]) for n in track["model_notes"])
        for event in track["events"]:
            attacks.update(
                (event["start"], n) for n in event["pitches"] if n not in event["continued"]
            )
    measured = [t for bar in doc["timeline"] for t in bar["beats"]]
    error = [abs(t - u) for t, u in zip(beats, measured)]
    return {
        "quantized_pitch_and_onset": note_metrics(truth, [Attack(n, t) for t, n in attacks], 0.08),
        "raw_model_pitch_and_onset": note_metrics(truth, raw, 0.08) if raw else None,
        "first_downbeat_error_ms": round(
            1000 * abs(doc["first_downbeat"]["seconds"] - beats[0]), 2
        ),
        "first_downbeat_method": doc["first_downbeat"]["method"],
        "beat_mae_ms": round(1000 * float(np.mean(error)), 2),
        "reference_beat_count": len(beats),
        "estimated_beat_count": len(measured),
        "tempo": doc["tempo"],
        "tempo_source": doc["tempo_source"],
        "track_origins": sorted({t["origin"] for t in doc["tracks"]}),
    }


def run(folder: Path, full: bool = False, *, steps_per_beat: int = 2) -> dict[str, Any]:
    master, keys, truth, beats = compose(folder / "fixture")
    analyzer = AudioAnalyzer()
    cases = [("supplied_dsp", "dsp", {"keys": keys}), ("master_dsp", "dsp", None)]
    runtime_available = importlib.util.find_spec("onnxruntime") is not None
    if MODEL.is_file() and runtime_available:
        cases.append(("supplied_model", "auto", {"keys": keys}))
    if full:
        cases.extend(
            [("master_four_stems", "demucs", None), ("master_six_stems", "demucs-6s", None)]
        )
    runs = {}
    for name, backend, stems in cases:
        doc = analyzer.analyze(
            master, folder / name, backend=backend, stems=stems, steps_per_beat=steps_per_beat
        )
        runs[name] = measure(doc, truth, beats)
    return {
        "fixture": "Original synthetic eight-second polyphonic keys with a mono kick",
        "scope": "One known-answer signal. Master cases pool pitched attacks across tracks; instrument assignment and perception are unscored.",
        "steps_per_beat": steps_per_beat,
        "model_checkpoint_present": MODEL.is_file(),
        "model_runtime_present": runtime_available,
        "cases": runs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, help="Output directory for source evidence, fixture and metrics.json"
    )
    parser.add_argument(
        "--full", action="store_true", help="Also run both real CPU separation models"
    )
    parser.add_argument("--steps-per-beat", type=int, choices=(1, 2, 4), default=2)
    args = parser.parse_args()
    result = run(args.output, args.full, steps_per_beat=args.steps_per_beat)
    encoded = json.dumps(result, indent=2, allow_nan=False)
    (args.output / "metrics.json").write_text(encoded + "\n")
    print(encoded)


if __name__ == "__main__":
    main()
