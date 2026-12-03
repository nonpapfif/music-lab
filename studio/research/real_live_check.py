"""Measure separation agreement across overlapping excerpts without ground truth."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from research.separation_benchmark import (
    DEFAULT,
    MEGA,
    RATE,
    Audio,
    dump,
    finite,
    priority_estimates,
    read_audio,
    render_default,
    render_worker,
    si_sdr,
)
from stem_separation.registry import PACKAGED_REGISTRY, read_models
from stem_separation.runtime import assets_root, file_sha256


def correlation(a: Audio, b: Audio) -> float:
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)
    denominator = float(np.sqrt(np.sum(a**2) * np.sum(b**2)))
    return float(np.sum(a * b) / denominator) if denominator else float("nan")


def agreement(a: Audio, b: Audio) -> dict[str, float | None]:
    if a.shape != b.shape:
        raise ValueError("Overlap sample clocks differ")
    return {
        "correlation": finite(correlation(a, b)),
        "relative_si_sdr_db": finite(si_sdr(a, b)),
        "relative_difference_rms": finite(
            float(np.sqrt(np.mean((a - b) ** 2) / max(float(np.mean(a**2)), 1e-12)))
        ),
    }


def overlap(a: Audio, b: Audio, delta: int) -> tuple[Audio, Audio]:
    if not 0 < delta < len(a) or len(a) != len(b):
        raise ValueError("Expected equal windows with a positive overlap")
    return a[delta:], b[:-delta]


def process_clip(
    source: Path, start: int, seconds: int, output: Path, models: dict[str, Any]
) -> dict[str, dict[str, Audio]]:
    output.mkdir(parents=True, exist_ok=True)
    clip = output / "source.wav"
    frames = seconds * RATE
    data, rate = sf.read(source, start=start * RATE, frames=frames, always_2d=True)
    if rate != RATE or data.shape != (frames, 2):
        raise ValueError("Live source must be stereo, 44.1 kHz and cover the entire excerpt")
    if clip.exists():
        np.testing.assert_array_equal(read_audio(clip, frames), data)
    else:
        sf.write(clip, data, RATE, subtype="FLOAT")
    python = assets_root() / "environments/msst/bin/python"
    sw_paths = render_default(
        clip, output / DEFAULT, python, models["bs-roformer-sw-fixed-installed"]
    )
    targets = [
        "vocal",
        "bass",
        "guitar",
        "piano",
        "keys",
        "synth",
        "organ",
        "acoustic-guitar",
        "electric-guitar",
    ]
    mega_paths = render_worker(clip, output / MEGA, python, models[MEGA], targets)
    systems = {
        DEFAULT: {name: read_audio(path, frames) for name, path in sw_paths.items()},
        MEGA: {name: read_audio(path, frames) for name, path in mega_paths.items()},
    }
    results = priority_estimates(systems)
    results["initial-live-candidate"] = {
        "guitar": results["average-sw-mega"]["guitar"],
        "piano": results["average-sw-mega"]["piano"],
        "keys": results[MEGA]["keys"],
        "synth": results[MEGA]["synth"],
    }
    results["live-video-ensemble"] = {
        "guitar": results[DEFAULT]["guitar"],
        "piano": results[MEGA]["piano"],
        "keys": results["average-sw-mega"]["keys"],
        "synth": results[MEGA]["synth"],
    }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--start", required=True, type=int)
    parser.add_argument("--delta", type=int, default=10)
    parser.add_argument("--seconds", type=int, default=24)
    args = parser.parse_args()
    if file_sha256(args.source) != args.sha256:
        raise ValueError("Live source differs from the documented recording")
    if not 0 < args.delta < args.seconds:
        raise ValueError("The excerpts must overlap")
    models = {model["id"]: model for model in read_models(PACKAGED_REGISTRY)}
    a = process_clip(args.source, args.start, args.seconds, args.output / "first", models)
    b = process_clip(
        args.source, args.start + args.delta, args.seconds, args.output / "second", models
    )
    results = {
        method: {
            stem: agreement(*overlap(data, b[method][stem], args.delta * RATE))
            for stem, data in stems.items()
        }
        for method, stems in a.items()
    }
    cross_model = {
        stem: agreement(a[DEFAULT][stem], a[MEGA][stem])
        for stem in ("guitar", "piano", "keys", "synth")
    }
    guitar_keys = {
        method: finite(correlation(stems["guitar"], stems["keys"]))
        for method, stems in a.items()
        if "guitar" in stems and "keys" in stems
    }
    dump(
        args.output / "stability.json",
        {
            "reference_available": False,
            "source": str(args.source),
            "sha256": args.sha256,
            "first_start_seconds": args.start,
            "second_start_seconds": args.start + args.delta,
            "duration_seconds": args.seconds,
            "overlap_seconds": args.seconds - args.delta,
            "overlap_agreement": results,
            "cross_model_agreement_first": cross_model,
            "guitar_keys_correlation_first": guitar_keys,
            "note": "Agreement and cross-stem correlation are not SDR or ground-truth bleed estimates.",
        },
    )


if __name__ == "__main__":
    main()
