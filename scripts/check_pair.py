from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from numpy.typing import NDArray
from scipy.ndimage import uniform_filter1d
from scipy.signal import correlate, correlation_lags, resample_poly


def energy_envelope(audio: NDArray[np.float32], sample_rate: int) -> NDArray[np.float64]:
    energy = np.mean(np.square(audio.astype(np.float64)), axis=1)
    envelope = np.sqrt(np.maximum(uniform_filter1d(energy, max(1, sample_rate // 100)), 0))
    divisor = math.gcd(sample_rate, 1000)
    return np.asarray(resample_poly(envelope, 1000 // divisor, sample_rate // divisor))


def estimate_lag(
    dry: NDArray[np.float64], wet: NDArray[np.float64], max_lag_ms: int = 250
) -> dict[str, float | str]:
    dry = dry - dry.mean()
    wet = wet - wet.mean()
    norm = float(np.linalg.norm(dry) * np.linalg.norm(wet))
    if norm < 1e-12:
        return {"status": "unresolved_low_envelope_variation"}
    values = correlate(wet, dry, mode="full", method="fft")
    lags = correlation_lags(len(wet), len(dry), mode="full")
    selected = np.abs(lags) <= max_lag_ms
    index = int(np.argmax(values[selected]))
    lag = int(lags[selected][index])
    return {
        "status": "unresolved_boundary_peak" if abs(lag) == max_lag_ms else "candidate",
        "wet_lag_ms": float(lag),
        "envelope_correlation": float(values[selected][index] / norm),
    }


def describe_audio(path: Path) -> tuple[NDArray[np.float32], int, dict[str, Any]]:
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if len(audio) == 0 or not np.isfinite(audio).all():
        raise ValueError(f"Audio must be nonempty and finite: {path}")
    info = sf.info(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    report = {
        "path": str(path.resolve()),
        "sha256": digest,
        "sample_rate": sample_rate,
        "channels": audio.shape[1],
        "duration_seconds": len(audio) / sample_rate,
        "subtype": info.subtype,
        "peak": float(np.max(np.abs(audio))),
        "near_full_scale_sample_fraction": float(np.mean(np.abs(audio) >= 0.9999)),
    }
    return audio, sample_rate, report


def inspect_pair(dry_path: Path, wet_path: Path) -> dict[str, Any]:
    dry, dry_rate, dry_info = describe_audio(dry_path)
    wet, wet_rate, wet_info = describe_audio(wet_path)
    dry_env = energy_envelope(dry, dry_rate)
    wet_env = energy_envelope(wet, wet_rate)
    common = min(len(dry_env), len(wet_env))
    window = min(common, 8000)
    starts = sorted({0, (common - window) // 2, common - window})
    estimates = []
    for start in starts:
        lag = estimate_lag(dry_env[start : start + window], wet_env[start : start + window])
        estimates.append({"window_start_seconds": start / 1000, **lag})
    return {
        "dry": dry_info,
        "wet": wet_info,
        "alignment": estimates,
        "lag_sign": "Positive wet_lag_ms means wet arrives later than dry",
        "alignment_status": "estimated_not_verified",
        "audio_shifted": False,
        "limits": "Effects can move envelope peaks; candidates do not prove hardware latency",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect a DI/wet pair without changing audio")
    parser.add_argument("--dry", type=Path, required=True)
    parser.add_argument("--wet", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = inspect_pair(args.dry, args.wet)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Pair inspection saved: {args.output}")
