"""Measure the legacy beat candidates and ten-second signal features."""

from pathlib import Path
from typing import Any


def measure(source: Path) -> dict[str, Any]:
    import librosa
    import numpy as np

    y, rate = librosa.load(source, sr=22050, mono=True)
    onset = librosa.onset.onset_strength(y=y, sr=rate)
    tempo, beats = librosa.beat.beat_track(onset_envelope=onset, sr=rate)
    centroid = librosa.feature.spectral_centroid(y=y, sr=rate)[0]
    rms = librosa.feature.rms(y=y)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=rate)
    sections = []
    for start in range(0, int(len(y) / rate) + 1, 10):
        selected = (times >= start) & (times < start + 10)
        if selected.any():
            sections.append(
                {
                    "start_seconds": start,
                    "rms": float(np.mean(rms[selected])),
                    "spectral_centroid_hz": float(np.mean(centroid[selected])),
                }
            )
    return {
        "duration_seconds": len(y) / rate,
        "mono_measurement_rate": rate,
        "estimated_bpm": float(np.asarray(tempo).reshape(-1)[0]),
        "beat_candidates_seconds": librosa.frames_to_time(beats, sr=rate).tolist(),
        "sections": sections,
        "meter_verified": False,
        "limitation": "Energy and centroid do not identify an effect or instrument.",
    }
