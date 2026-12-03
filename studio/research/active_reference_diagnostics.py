"""Distinguish nearly silent reference frames from meaningful instrument activity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from research.separation_benchmark import RATE, dump, finite, read_audio

REFERENCE_FLOOR_RMS = 1e-5  # -100 dBFS, below typical live-video audio noise floors


def active_frame_diagnostics(
    reference: np.ndarray, scores: list[float | None], floor: float = REFERENCE_FLOOR_RMS
) -> dict[str, Any]:
    frame_rms = [
        float(np.sqrt(np.mean(reference[i * RATE : (i + 1) * RATE] ** 2)))
        for i in range(len(scores))
    ]
    active = [
        value
        for value, rms in zip(scores, frame_rms, strict=True)
        if rms >= floor and value is not None
    ]
    return {
        "reference_floor_rms": floor,
        "active_reference_frames": len(active),
        "below_floor_frames": sum(rms < floor for rms in frame_rms),
        "active_sdr_db": finite(float(np.median(active))) if active else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mono", action="store_true")
    args = parser.parse_args()
    results = {}
    for path in sorted(args.runs.glob("*/priority-metrics-*.json")):
        result = json.loads(path.read_text())
        track = result["track"]
        row = {}
        for name, values in result["scores"].items():
            reference_path = args.data / track / f"{name}.wav"
            reference = read_audio(reference_path, sf.info(reference_path).frames, args.mono)
            row[name] = {
                "standard_sdr_db": values["sdr_db"],
                **active_frame_diagnostics(reference, values["sdr_frames_db"]),
            }
        results[f"{track}/{result['method']}"] = row
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dump(args.output, results)


if __name__ == "__main__":
    main()
