"""Exact-clock artificial fixture comparison against pYIN."""

import argparse
import json
import time
from pathlib import Path
from typing import Any

import librosa
import mido
import numpy as np

from acoustic.features import RATE, Audio
from acoustic.guitar_contour import HOP, contour
from acoustic.transcription_media import decode


def truth(path: Path, times: Audio) -> Audio:
    clock = 0.0
    note = None
    bend = 0.0
    states = []
    for message in mido.MidiFile(path):
        clock += message.time
        if message.type == "note_on" and message.velocity:
            note = message.note
        elif message.type == "note_off" or (message.type == "note_on" and not message.velocity):
            note = None
        elif message.type == "pitchwheel":
            bend = message.pitch / 8192 * 4
        states.append((clock, note + bend if note is not None else np.nan))
    index = np.searchsorted([t for t, _ in states], times, side="right") - 1
    return np.array([states[i][1] if i >= 0 else np.nan for i in index])


def measure(expected: Audio, estimated: Audio) -> dict[str, float]:
    valid = np.isfinite(expected)
    voiced = valid & np.isfinite(estimated)
    error = abs(expected[voiced] - estimated[voiced]) * 100
    return {
        "voiced_recall": float(float(voiced.sum()) / int(valid.sum())),
        "rpa50": float(float((error < 50).sum()) / int(valid.sum())),
        "rpa20": float(float((error < 20).sum()) / int(valid.sum())),
        "median_cents": float(np.median(error)),
        "p95_cents": float(np.quantile(error, 0.95)),
    }


def evaluate(folder: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(folder.glob("*.wav")):
        x = decode(path)
        start = time.monotonic()
        c = contour(x)
        elapsed = time.monotonic() - start
        rows.append(
            {
                "audio": path.name,
                "method": "whole-stem",
                "seconds": elapsed,
                **measure(truth(folder / "fixture.mid", c.times), c.pitch),
            }
        )
        start = time.monotonic()
        pitch, _, _ = librosa.pyin(
            x, fmin=70, fmax=1500, sr=RATE, frame_length=1024, hop_length=HOP
        )
        elapsed = time.monotonic() - start
        t = np.arange(len(pitch), dtype=np.float64) * HOP / RATE
        rows.append(
            {
                "audio": path.name,
                "method": "pyin",
                "seconds": elapsed,
                **measure(truth(folder / "fixture.mid", t), 69 + 12 * np.log2(pitch / 440)),
            }
        )
        print(rows[-2:], flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(args.fixture), indent=2))
