"""Known-answer audio fixture and note matching metrics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.optimize import linear_sum_assignment

from .features import RATE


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
