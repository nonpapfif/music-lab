"""Reproducible known-answer audio fixture and end-to-end metrics."""

from __future__ import annotations

import argparse
import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]
from scipy.optimize import linear_sum_assignment

from .analyzer import AudioAnalyzer
from .features import RATE
from .note_model import MODEL


@dataclass(frozen=True)
class Attack:
    pitch: int
    start: float


def compose(folder: Path) -> tuple[Path, Path, list[Attack], list[float]]:
    folder.mkdir(parents=True, exist_ok=True)
    # Constant beat, two voicings, an eighth-note rest, and a repeated-note attack.
    beats = [i * 0.5 for i in range(16)]
    notes = [
        (0.0, [60, 64, 67]),
        (0.5, [62]),
        (1.0, [64]),
        (1.75, [67]),
        (2.0, [65, 69, 72]),
        (2.5, [67]),
        (3.0, [69]),
        (3.5, [69]),
    ]
    truth: list[Attack] = []
    keys = np.zeros(RATE * 8)
    for base in (0.0, 4.0):
        for offset, pitches in notes:
            begin = base + offset
            duration = 0.20 if offset == 1.75 else 0.42
            t = np.arange(round(duration * RATE)) / RATE
            envelope = (
                np.minimum(t / 0.009, 1) * np.exp(-2 * t) * np.minimum((duration - t) / 0.025, 1)
            )
            for pitch in pitches:
                hz = 440 * 2 ** ((pitch - 69) / 12)
                wave = np.sin(2 * np.pi * hz * t) + 0.15 * np.sin(4 * np.pi * hz * t)
                start = round(begin * RATE)
                keys[start : start + len(t)] += wave * envelope * 0.16
                truth.append(Attack(pitch, begin))
    mix = keys.copy()
    t = np.arange(round(0.13 * RATE)) / RATE
    kick = 0.30 * np.sin(2 * np.pi * (48 * t + 0.38 * (1 - np.exp(-45 * t)))) * np.exp(-28 * t)
    for beat in beats:
        i = round(beat * RATE)
        mix[i : i + len(kick)] += kick
    mix_path, keys_path = folder / "master.wav", folder / "keys.wav"
    sf.write(mix_path, mix, RATE)
    sf.write(keys_path, keys, RATE)
    return mix_path, keys_path, truth, beats


def note_metrics(truth: list[Attack], predicted: list[Attack], tolerance: float) -> dict[str, Any]:
    # Minimize missed matches before timing error, independently for each exact pitch.
    errors: list[float] = []
    for pitch in {n.pitch for n in truth} & {n.pitch for n in predicted}:
        left = np.array([n.start for n in truth if n.pitch == pitch])
        right = np.array([n.start for n in predicted if n.pitch == pitch])
        delta = np.abs(left[:, None] - right)
        invalid = (min(len(left), len(right)) + 1) * (tolerance + 1)
        rows, cols = linear_sum_assignment(np.where(delta <= tolerance, delta, invalid))
        errors.extend(float(d) for d in delta[rows, cols] if d <= tolerance)
    count = len(errors)
    return {
        "reference": len(truth),
        "estimated": len(predicted),
        "matches": count,
        "precision": round(count / max(1, len(predicted)), 4),
        "recall": round(count / max(1, len(truth)), 4),
        "f1": round(2 * count / max(1, len(truth) + len(predicted)), 4),
        "matched_onset_mae_ms": round(float(np.mean(errors)) * 1000, 2) if errors else None,
        "tolerance_ms": round(tolerance * 1000),
    }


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
