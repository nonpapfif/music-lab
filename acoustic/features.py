"""Spectral and amplitude measurements on 22.05 kHz mono reference audio."""

import itertools
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import signal

Audio = NDArray[np.float64]
RATE = 22050
HOP = 220
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def _rms(x: Audio) -> float:
    return float(np.sqrt(np.mean(x * x))) if len(x) else 0.0


def _db(x: Audio) -> float:
    return round(20 * math.log10(max(1e-6, _rms(x))), 2)


def _onsets(x: Audio) -> Audio:
    padded = np.pad(x, (512, 512))
    frames = np.lib.stride_tricks.sliding_window_view(padded, 1024)[::HOP]
    flux = np.zeros(len(frames))
    previous = np.zeros(513)
    for start in range(0, len(frames), 2048):
        block = frames[start : start + 2048]
        spectra = np.log1p(10 * abs(np.fft.rfft(block * np.hanning(1024))))
        delta = np.diff(spectra, axis=0, prepend=previous[None, :])
        flux[start : start + len(block)] = np.maximum(0, delta).mean(axis=1)
        previous = spectra[-1]
    return flux


def _tones(x: Audio, low: int, high: int) -> tuple[list[int], float]:
    if len(x) < RATE * 0.04 or _rms(x) < 0.0006:
        return [], 0.0
    n = max(8192, 1 << (len(x) - 1).bit_length())
    power = abs(np.fft.rfft(x * np.hanning(len(x)), n)) ** 2
    peaks = signal.find_peaks(power)[0]
    peaks = peaks[(peaks > 0) & (power[peaks] > np.max(power) * 0.055)]
    ranked = sorted(peaks, key=lambda i: -power[i])
    notes: list[int] = []
    fundamentals: list[float] = []
    concentration = 0.0
    width = max(2, math.ceil(2 * n / len(x)))
    total_power = max(float(power.sum()), 1e-16)
    for i in ranked:
        hz = i * RATE / n
        pitch = round(69 + 12 * math.log2(hz / 440))
        if not low <= pitch <= high or pitch in notes:
            continue
        if any(abs(hz / base - round(hz / base)) < 0.035 for base in fundamentals):
            continue
        concentration += float(
            power[max(0, i - width) : i + width + 1].sum() / total_power
        )
        fundamentals.append(hz)
        notes.append(pitch)
        if len(notes) == 3:
            break
    return (notes, min(0.94, concentration)) if concentration >= 0.34 else ([], 0.0)


def _effects(x: Audio) -> dict[str, Any]:
    # Sparse, isolated transients allow a delayed copy to be compared in the waveform.
    env = _onsets(x)
    indices = signal.find_peaks(env, height=max(0.012, float(np.max(env)) * 0.12), distance=8)[0]
    lags: list[float] = []
    for a, b in itertools.pairwise(indices):
        delay = (b - a) * HOP / RATE
        if not 0.085 < delay < 0.65:
            continue
        left = x[a * HOP : a * HOP + 1024]
        right = x[b * HOP : b * HOP + 1024]
        if len(right) != 1024 or not 0.12 * _rms(left) < _rms(right) < 0.75 * _rms(left):
            continue
        similarity = np.max(abs(signal.correlate(left, right, mode="full")))
        if similarity / max(1e-12, np.linalg.norm(left) * np.linalg.norm(right)) > 0.74:
            lags.append(delay)
    delay_ms = None
    if len(lags) >= 2 and np.std(lags) < 0.025:
        delay_ms = round(float(np.median(lags)) * 1000)
    block = RATE // 100
    frames = x[: len(x) // block * block].reshape(-1, block)
    levels = np.sqrt(np.mean(frames**2, axis=1))
    modulation: list[float] = []
    tails: list[float] = []
    # Report envelope periodicity on sustained material only.
    for offset in range(0, len(levels) - 199, 200):
        contour = levels[offset : offset + 200]
        mean = float(np.mean(contour))
        if mean < 0.001 or np.min(contour) < 0.18 * mean:
            continue
        freq, psd = signal.periodogram(contour / mean, fs=RATE / block, window="hann")
        band = (freq >= 2) & (freq <= 10)
        k = int(np.argmax(psd[band]))
        if np.std(contour) / mean > 0.09 and psd[band][k] > 0.60 * np.sum(psd):
            modulation.append(float(freq[band][k]))
    # A smooth, isolated energy decay can also come from the instrument's release.
    for onset, following in itertools.pairwise(indices):
        if (following - onset) * HOP < RATE * 0.42:
            continue
        i = round(onset * HOP / block) + 5
        tail = levels[i : i + 30]
        if len(tail) < 30 or np.min(tail) < 0.0003:
            continue
        db = 20 * np.log10(tail)
        slope, intercept = np.polyfit(np.arange(30), db, 1)
        if slope < -0.22 and np.std(db - (slope * np.arange(30) + intercept)) < 2.0:
            tails.append(float(-20 / slope * block / RATE))
    mod_hz = round(float(np.median(modulation)), 2) if modulation else None
    tail_s = round(float(np.median(tails)), 3) if len(tails) >= 2 else None
    return {
        "delay_candidate_ms": delay_ms,
        "matched_transient_pairs": len(lags),
        "modulation": "periodic amplitude candidate" if mod_hz else "undetermined",
        "amplitude_modulation_hz": mod_hz,
        "reverb": "decay tail candidate" if tail_s else "undetermined",
        "decay_20db_seconds": tail_s,
        "limitation": "Repeated performances can mimic echoes; tails and modulation are ambiguous.",
    }


def _chord(notes: list[int]) -> str | None:
    pcs = {n % 12 for n in notes}
    matches = [
        NAMES[root] + quality
        for root in range(12)
        for quality, third in [("", 4), ("m", 3)]
        if pcs == {root, (root + third) % 12, (root + 7) % 12}
    ]
    return matches[0] if len(matches) == 1 else None


def _key(hist: Audio) -> str | None:
    if np.count_nonzero(hist) < 5 or np.ptp(hist) < 1e-9:
        return None
    scores = sorted(
        [
            (float(np.corrcoef(hist, np.roll(profile, root))[0, 1]), NAMES[root] + mode)
            for root in range(12)
            for mode, profile in [
                (
                    " major",
                    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
                ),
                (
                    " minor",
                    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
                ),
            ]
        ],
        reverse=True,
    )
    return scores[0][1] if scores[0][0] > 0.45 and scores[0][0] - scores[1][0] > 0.04 else None


def mix_support(mix: Audio, events: list[dict[str, Any]]) -> None:
    """Measure mix energy at each proposed MIDI fundamental against nearby bins."""
    for event in events:
        clip = mix[round(event["start"] * RATE) : round(event["end"] * RATE)]
        if len(clip) < RATE * 0.04 or event["method"] == "drum_transient":
            event["mix_pitch_contrast_db"] = None
            continue
        nfft = max(8192, 1 << (len(clip) - 1).bit_length())
        spectrum = abs(np.fft.rfft(clip * np.hanning(len(clip)), nfft))
        contrast = {}
        for pitch in event["pitches"]:
            center = round(440 * 2 ** ((pitch - 69) / 12) * nfft / RATE)
            width = max(1, round(nfft / len(clip)))
            left = spectrum[max(0, center - 5 * width) : max(0, center - 2 * width)]
            right = spectrum[center + 2 * width : center + 5 * width + 1]
            floor = max(0.000001, float(np.median(np.r_[left, right])))
            peak = float(np.max(spectrum[max(0, center - width) : center + width + 1]))
            contrast[str(pitch)] = round(20 * math.log10(max(1e-6, peak) / floor), 1)
        event["mix_pitch_contrast_db"] = contrast
