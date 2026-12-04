"""Waveform verification of the frozen authored DI note labels (no decoder access)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal

from research.real_guitar_gt import audio_clock, digest

Record = dict[str, Any]


def spectrum(y: np.ndarray, rate: int, start: float, duration: float) -> np.ndarray:
    x = y[max(0, round(start * rate)) : round((start + duration) * rate)]
    return abs(np.fft.rfft(x * np.hanning(len(x)), n=65536))


def nearest_power(mag: np.ndarray, rate: int, pitch: int) -> float:
    hz = 440 * 2 ** ((pitch - 69) / 12)
    lo = max(1, round(hz * 2 ** (-0.5 / 12) * 65536 / rate))
    hi = round(hz * 2 ** (0.5 / 12) * 65536 / rate) + 1
    return float(20 * np.log10(max(float(mag[lo:hi].max()), 1e-12) / max(float(mag.max()), 1e-12)))


def peak_pitch(y: np.ndarray, rate: int, start: float, pitch: int, radius: float) -> float:
    m = spectrum(y, rate, start, 0.06)
    hz = 440 * 2 ** ((pitch - 69) / 12)
    lo = round(hz * 2 ** (-radius / 12) * 65536 / rate)
    hi = round(hz * 2 ** (radius / 12) * 65536 / rate)
    k = lo + int(np.argmax(m[lo : hi + 1]))
    return float(69 + 12 * np.log2(k * rate / 65536 / 440))


def measured_cut(energy: np.ndarray, start: float, end: float, next_attack: float) -> Record | None:
    """Conservative 20-ms envelope fall around an explicitly written mute/cut."""
    left = max(4, round((max(start + 0.06, end - 0.16)) * 200))
    right = min(len(energy) - 5, round(min(end + 0.16, next_attack - 0.025) * 200))
    if right <= left:
        return None
    drops = []
    for k in range(left, right + 1):
        prior = float(np.sqrt(np.mean(energy[k - 4 : k] ** 2)))
        after = float(np.sqrt(np.mean(energy[k : k + 4] ** 2)))
        drops.append((20 * np.log10((prior + 1e-6) / (after + 1e-6)), prior, k))
    drop, prior, k = max(drops)
    if drop < 12 or prior < 0.0003:
        return None
    return {"end": k / 200, "drop_db": float(drop), "authored_end": end}


def verify(root: Path) -> None:
    frozen = json.loads((root / "di-tab-v1.json").read_text())
    receipts = []
    for item in frozen["items"]:
        if item["condition"] != "DI":
            continue
        path = Path(item["source"])
        if digest(path) != item["source_sha256"]:
            raise ValueError("Changed DI")
        y, e, _, rate = audio_clock(path)
        rows = []
        starts = sorted({n["start"] for n in item["reference"]})
        for intended, performed in zip(item["intended"], item["reference"], strict=True):
            m = spectrum(y, rate, performed["start"] + 0.055, 0.15)
            peaks = signal.find_peaks(m)[0]
            peaks = peaks[(peaks * rate / 65536 >= 65) & (peaks * rate / 65536 <= 1500)]
            top = sorted(peaks, key=lambda a: m[a], reverse=True)[:15]
            row: Record = {
                "bar": performed["bar"],
                "step": performed["step"],
                "start": performed["start"],
                "intended_pitch": intended["pitch"],
                "corrected_pitch": performed["pitch"],
                "top_peaks_midi": [
                    round(float(69 + 12 * np.log2(k * rate / 65536 / 440)), 2) for k in top
                ],
                "corrected_fundamental_db": nearest_power(m, rate, performed["pitch"]),
                "intended_fundamental_db": nearest_power(m, rate, intended["pitch"]),
            }
            short = performed["bar"] in (1, 6, 8) or (
                performed["bar"] == 4 and performed["step"] in (0, 2)
            )
            if short:
                future = next((t for t in starts if t > performed["start"] + 0.05), len(y) / rate)
                cut = measured_cut(e, performed["start"], performed["end"], future)
                if cut:
                    row["cut"] = cut
                    row["measured_reference"] = {**performed, "end": cut["end"]}
            rows.append(row)
        bend = [
            {"time": float(t), "pitch": peak_pitch(y, rate, float(t), 69, 3.0)}
            for t in np.arange(16.10, 18.55, 0.04)
        ]
        vibrato = [
            {"time": float(t), "pitch": peak_pitch(y, rate, float(t), 76, 1.5)}
            for t in np.arange(18.8, 21.25, 0.04)
        ]
        pm = []
        for n in item["reference"]:
            if n["bar"] != 3:
                continue
            k = round(n["start"] * 200)
            early = float(np.sqrt(np.mean(e[k + 2 : k + 12] ** 2)))
            late = float(np.sqrt(np.mean(e[k + 36 : k + 48] ** 2)))
            pm.append(
                {"step": n["step"], "decay_db": 20 * np.log10((early + 1e-8) / (late + 1e-8))}
            )
        receipts.append(
            {"id": item["id"], "notes": rows, "bend": bend, "vibrato": vibrato, "palm_mute": pm}
        )
    (root / "di-waveform-verification.json").write_text(json.dumps(receipts, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    verify(p.parse_args().root)
