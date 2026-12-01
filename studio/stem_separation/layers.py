"""Measure layer activity and retain uncertainty in the instrument map."""

import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from numpy.typing import NDArray
from scipy import signal

RATE = 22050
Audio = NDArray[np.float64]


def _rms(samples: Audio) -> float:
    return float(np.sqrt(np.mean(samples * samples))) if len(samples) else 0.0


def _db(samples: Audio) -> float:
    return round(20 * math.log10(max(1e-6, _rms(samples))), 2)


def relative_residual_db(mix: Audio, residual: Audio) -> float:
    return round(20 * float(np.log10(max(_rms(residual), 1e-6) / max(_rms(mix), 1e-6))), 2)


def _decode(path: Path) -> Audio:
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    mono = audio.mean(axis=1, dtype=np.float64)
    if rate == RATE:
        return mono
    divisor = math.gcd(rate, RATE)
    return signal.resample_poly(mono, RATE // divisor, rate // divisor)


def measure_layers(
    reference: Path, stems: dict[str, Path], timeline: dict[str, Any]
) -> dict[str, Any]:
    from .attribution import ambiguous_bass_bars

    mix = _decode(reference)
    tracks = {name: _decode(path) for name, path in stems.items()}
    bars = timeline["bars"]
    ambiguity: dict[int, dict[str, float]] = {}
    if {"bass", "drums", "other"} <= tracks.keys():
        ambiguity = ambiguous_bass_bars(tracks["bass"], tracks["other"], tracks["drums"], bars)
    layers: list[dict[str, Any]] = []
    for name, samples in tracks.items():
        regions = []
        for bar in bars:
            start, end = bar["start"], bar["end"]
            window = slice(round(start * RATE), round(end * RATE))
            mix_level = _db(mix[window])
            level = _db(samples[window])
            region: dict[str, Any] = {
                "bar": bar["bar"],
                "start_seconds": start,
                "end_seconds": end,
                "rms_dbfs": level,
                "relative_mix_db": round(level - mix_level, 2),
            }
            if name == "bass" and bar["bar"] in ambiguity:
                region["possible_accompaniment"] = ambiguity[bar["bar"]]
            regions.append(region)
        layers.append(
            {
                "layer_id": name,
                "family": name,
                "label": name,
                "presence": "unresolved",
                "evidence": "model output and measured levels",
                "listening_review": "not_reviewed",
                "regions": regions,
            }
        )
    residual = mix.copy()
    for samples in tracks.values():
        residual -= samples
    return {
        "layers": layers,
        "mix_minus_selected_stems_db": relative_residual_db(mix, residual),
    }
