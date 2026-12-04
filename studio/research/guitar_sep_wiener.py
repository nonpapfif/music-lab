"""Multi-model Wiener refinement of the guitar stem (live round 3, candidate family 1).

The guitar estimate is a soft mask on the mixture STFT. The guitar spectrogram comes from a
weighted magnitude of several model guitar estimates. The remainder spectrogram comes from the
mixture minus the weighted guitar waveform, so guitar and remainder always sum to the mixture.
Only the round 2 validation tracks are read by the sweep.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import signal

from research.live_round2 import MEGA_TARGETS, SW_ID, SW_TARGETS, delivered, score
from research.separation_benchmark import MEGA, Audio, dump, read_audio

EPS = 1e-10
SOURCES = ("sw", "mega", "mega-subtypes")
LEVELS = ("mask", "match")
METRIC_KEYS = {"sdr": "sdr_db", "si_sdr": "si_sdr_db", "active_sdr": "active_sdr_db"}
Spectrum = NDArray[np.complex128]


def stft(data: Audio, n_fft: int) -> Spectrum:
    """Per-channel STFT, shape (channels, bins, frames), Hann window, 75% overlap."""
    _, _, spectrum = signal.stft(
        data.T, window="hann", nperseg=n_fft, noverlap=3 * n_fft // 4, boundary="even"
    )
    return np.asarray(spectrum, dtype=np.complex128)


def istft(spectrum: Spectrum, n_fft: int, frames: int) -> Audio:
    _, data = signal.istft(spectrum, window="hann", nperseg=n_fft, noverlap=3 * n_fft // 4)
    result = np.zeros((frames, spectrum.shape[0]))
    length = min(frames, data.shape[1])
    result[:length] = data[:, :length].T
    return result


def soft_mask(guitar: NDArray[np.float64], rest: NDArray[np.float64], power: float) -> Any:
    target = guitar**power
    return target / (target + rest**power + EPS)


def wiener_guitar(
    mixture: Audio,
    guitar_estimates: Sequence[Audio],
    weights: Sequence[float],
    *,
    power: float = 2.0,
    n_fft: int = 4096,
    iterations: int = 0,
    level: str = "mask",
) -> Audio:
    """Mixture-consistent guitar estimate from weighted model guitar estimates.

    `iterations` re-estimates both magnitudes from the previous masked mixture. With power 1
    this update is a fixed point, so it only changes power > 1 settings.
    `level="match"` scales the result to the RMS of the weighted guitar waveform.
    """
    if len(guitar_estimates) != len(weights) or not guitar_estimates:
        raise ValueError("Each guitar estimate needs one weight")
    if any(weight < 0 for weight in weights) or not np.isclose(sum(weights), 1.0):
        raise ValueError("Weights must be non-negative and sum to one")
    if any(estimate.shape != mixture.shape for estimate in guitar_estimates):
        raise ValueError("Guitar estimates must match the mixture shape")
    if power <= 0 or iterations < 0 or level not in LEVELS:
        raise ValueError("Invalid Wiener setting")
    frames = mixture.shape[0]
    mix = stft(mixture, n_fft)
    guitar = sum(
        (weight * np.abs(stft(estimate, n_fft)))
        for weight, estimate in zip(weights, guitar_estimates, strict=True)
        if weight
    )
    waveform = sum(
        (weight * estimate) for weight, estimate in zip(weights, guitar_estimates, strict=True)
    )
    rest = np.abs(stft(mixture - waveform, n_fft))
    mask = soft_mask(np.asarray(guitar), rest, power)
    for _ in range(iterations):
        mask = soft_mask(mask * np.abs(mix), (1 - mask) * np.abs(mix), power)
    result = istft(mask * mix, n_fft, frames)
    if level == "match":
        target = float(np.sqrt(np.mean(np.asarray(waveform) ** 2)))
        current = float(np.sqrt(np.mean(result**2)))
        result = result * (target / current if current > EPS else 1.0)
    return result


def grid() -> list[dict[str, Any]]:
    """Predeclared validation grid: 32 mask settings and 8 level-matched settings."""
    weight_sets = ([1.0, 0.0, 0.0], [0.75, 0.0, 0.25], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0])
    settings: list[dict[str, Any]] = [
        {
            "weights": list(weights),
            "power": power,
            "n_fft": n_fft,
            "iterations": iterations,
            "level": "mask",
        }
        for weights, power, n_fft, iterations in itertools.product(
            weight_sets, (1.0, 2.0), (2048, 4096), (0, 1)
        )
    ]
    settings += [
        {"weights": list(weights), "power": power, "n_fft": 4096, "iterations": 0, "level": "match"}
        for weights, power in itertools.product(weight_sets, (1.0, 2.0))
    ]
    for setting in settings:
        label = "-".join(f"{value:g}" for value in setting["weights"])
        setting["id"] = (
            f"w{label}-p{setting['power']:g}-n{setting['n_fft']}"
            f"-i{setting['iterations']}-{setting['level']}"
        )
    return settings


def metrics(values: dict[str, Any]) -> dict[str, float]:
    return {name: float(values[key]) for name, key in METRIC_KEYS.items()}


def track_inputs(root: Path, track: str, frames: int) -> tuple[Audio, Audio, list[Audio]]:
    rendered = root / "rendered" / "validation" / track
    runs = root / "runs" / "validation" / track
    sw = {stem: read_audio(runs / SW_ID / f"{stem}.wav", frames) for stem in SW_TARGETS}
    mega = {stem: read_audio(runs / MEGA / f"{stem}.wav", frames) for stem in MEGA_TARGETS}
    mixture = read_audio(rendered / "mixture.wav", frames)
    estimates = [sw["guitar"], mega["guitar"], mega["acoustic-guitar"] + mega["electric-guitar"]]
    return mixture, read_audio(rendered / "guitar.wav", frames), estimates


def summary(deltas: dict[str, dict[str, float]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name in [*METRIC_KEYS, "mean_sdr_si"]:
        values = np.array([track[name] for track in deltas.values()])
        result[name] = {"mean_delta_db": float(values.mean()), "median": float(np.median(values))}
    return result


def select(results: dict[str, Any]) -> dict[str, Any]:
    """FROZEN.md rule: both mean deltas >= 0, then the highest mean of (dSDR + dSI) / 2."""
    eligible = [
        (value["summary"]["mean_sdr_si"]["mean_delta_db"], key)
        for key, value in results.items()
        if value["summary"]["sdr"]["mean_delta_db"] >= 0
        and value["summary"]["si_sdr"]["mean_delta_db"] >= 0
    ]
    if not eligible:
        return {"family": "multi-model-wiener", "selected": None, "reason": "no eligible setting"}
    _, key = max(eligible)
    return {
        "family": "multi-model-wiener",
        "selected": key,
        "setting": results[key]["setting"],
        "sources": list(SOURCES),
        "validation_summary": results[key]["summary"],
        "eligible_settings": len(eligible),
    }


def sweep(root: Path, output: Path, selected: Path) -> None:
    manifest = json.loads((root / "frozen-dataset.json").read_text())
    rows = [row for row in manifest["tracks"] if row["split"] == "validation"]
    settings = grid()
    report: dict[str, Any] = {
        "family": "multi-model-wiener",
        "root": str(root),
        "split": "validation",
        "tracks": [row["track"] for row in rows],
        "sources": list(SOURCES),
        "grid": settings,
        "baseline": {},
        "results": {},
    }
    dump(output, report)
    candidates: dict[str, dict[str, Any]] = {item["id"]: {} for item in settings}
    for row in rows:
        track = row["track"]
        mixture, reference, estimates = track_inputs(root, track, row["excerpt_frames"])
        base = metrics(score(reference, delivered(estimates[0])))
        stored = json.loads((root / "runs" / "validation" / track / "scores.json").read_text())
        recorded = metrics(stored["scores"]["guitar"]["sw"])
        error = max(abs(base[name] - recorded[name]) for name in METRIC_KEYS)
        if error > 1e-6:
            raise ValueError(f"Recomputed sw score differs from scores.json on {track}: {error}")
        report["baseline"][track] = base | {"max_abs_diff_vs_scores_json": error}
        for item in settings:
            options = {key: item[key] for key in ("power", "n_fft", "iterations", "level")}
            estimate = wiener_guitar(mixture, estimates, item["weights"], **options)
            candidates[item["id"]][track] = metrics(score(reference, delivered(estimate)))
        print(track, "done", flush=True)
    for item in settings:
        per_track = candidates[item["id"]]
        deltas = {
            track: {name: values[name] - report["baseline"][track][name] for name in METRIC_KEYS}
            for track, values in per_track.items()
        }
        for value in deltas.values():
            value["mean_sdr_si"] = (value["sdr"] + value["si_sdr"]) / 2
        report["results"][item["id"]] = {
            "setting": item,
            "scores": per_track,
            "deltas": deltas,
            "summary": summary(deltas),
        }
    dump(output, report)
    choice = select(report["results"])
    choice["validation_file"] = str(output)
    dump(selected, choice)
    digest = hashlib.sha256(selected.read_bytes()).hexdigest()
    selected.with_suffix(".sha256").write_text(f"{digest}  {selected.name}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="round2 directory")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--selected", required=True, type=Path)
    args = parser.parse_args()
    sweep(args.root, args.output, args.selected)


if __name__ == "__main__":
    main()
