"""Phase-insensitive LFO modulation measurements of sustained MiniFreak notes.

Pitch, level and spectral-centroid traces are measured on the held part of each
MIDI gate. Each detrended trace yields a modulation spectrum, a depth, a rate
and harmonic shape ratios. Comparisons use band energies, so LFO phase and the
exact note start do not matter.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from .match_features import Audio, NoteSpans

TRACES = ("pitch", "level", "centroid")
HOP_SECONDS = 0.005
WINDOW = 2048
ATTACK_SKIP = 0.30
RELEASE_SKIP = 0.05
MIN_SEGMENT = 0.8
LOW_HZ, HIGH_HZ = 1.5, 20.0
BANDS = 20
# Depth floors (noise) and audibility scales: cents, dB, cents.
FLOORS = {"pitch": 3.0, "level": 0.3, "centroid": 15.0}
SCALES = {"pitch": 20.0, "level": 2.0, "centroid": 120.0}
MIN_F0, MAX_F0 = 40.0, 1600.0
# A periodic LFO concentrates its trace energy near one modulation frequency.
MIN_PEAK_RATIO = 0.35
SILENT_DB = -60.0


@dataclass(frozen=True)
class TraceModulation:
    depth: float
    rate: float
    peak_ratio: float
    harmonics: tuple[float, float]
    bands: Audio

    def record(self) -> dict[str, Any]:
        return {
            "depth": self.depth,
            "rate_hz": self.rate,
            "peak_ratio": self.peak_ratio,
            "harmonic_ratios": list(self.harmonics),
        }


@dataclass(frozen=True)
class ModulationProfile:
    traces: dict[str, TraceModulation]
    seconds: float

    def salience(self) -> dict[str, float]:
        """Periodic depth above the noise floor, in audibility-scale units."""
        return {
            name: max(0.0, trace.depth * np.sqrt(trace.peak_ratio) - FLOORS[name]) / SCALES[name]
            if trace.peak_ratio >= MIN_PEAK_RATIO
            else 0.0
            for name, trace in self.traces.items()
        }

    def estimate(self) -> dict[str, Any]:
        """Estimated LFO rate, destination family and depth from the dominant trace."""
        salience = self.salience()
        name = max(salience, key=lambda key: salience[key])
        if salience[name] < 0.05:
            return {"modulated": False, "destination": "none", "salience": salience}
        trace = self.traces[name]
        # Timbre routes move the centroid without changing pitch; cutoff also moves level.
        destination = "pitch" if name == "pitch" else "timbre"
        if name != "pitch" and salience["level"] > 0.5 * salience["centroid"]:
            destination = "cutoff_or_level"
        return {
            "modulated": True,
            "trace": name,
            "destination": destination,
            "rate_hz": trace.rate,
            "depth": trace.depth,
            "harmonic_ratios": list(trace.harmonics),
            "salience": salience,
        }

    def record(self) -> dict[str, Any]:
        return {
            "measured_seconds": self.seconds,
            "traces": {name: trace.record() for name, trace in self.traces.items()},
            "estimate": self.estimate(),
        }


@lru_cache(maxsize=4)
def _band_edges(count: int) -> Audio:
    return np.geomspace(LOW_HZ, HIGH_HZ, count + 1)


def _frames(audio: Audio, rate: int, start: float, stop: float) -> Audio:
    hop = round(rate * HOP_SECONDS)
    first = round(start * rate)
    last = round(stop * rate) - WINDOW
    if last <= first:
        return np.empty((0, WINDOW))
    starts = np.arange(first, last, hop)
    return np.stack([audio[s : s + WINDOW] for s in starts])


def _pitch(frames: Audio, rate: int) -> Audio:
    """YIN cumulative-mean normalized difference fundamental, in cents above 1 Hz."""
    half = WINDOW // 2
    x = frames - frames.mean(axis=1, keepdims=True)
    size = 2 * WINDOW
    head = np.fft.rfft(x[:, :half], size, axis=1)
    full = np.fft.rfft(x, size, axis=1)
    # Cross-correlation of the first half with every lagged half window.
    cross = np.fft.irfft(np.conj(head) * full, size, axis=1)[:, :half]
    squares = np.cumsum(np.pad(x**2, ((0, 0), (1, 0))), axis=1)
    lags = np.arange(half)
    lagged_energy = squares[:, lags + half] - squares[:, lags]
    difference = np.maximum(squares[:, half : half + 1] + lagged_energy - 2 * cross, 0.0)
    normalized = np.ones_like(difference)
    running = np.cumsum(difference[:, 1:], axis=1) / lags[1:]
    normalized[:, 1:] = difference[:, 1:] / np.maximum(running, 1e-30)
    low = max(2, int(rate / MAX_F0))
    high = min(half - 2, int(rate / MIN_F0))
    window = normalized[:, low:high]
    below = window < 0.2
    first = np.where(below.any(axis=1), below.argmax(axis=1), window.argmin(axis=1))
    picks = np.empty(len(frames))
    for row_index, (row, index) in enumerate(zip(window, first, strict=True)):
        # Walk to the local minimum after the first threshold crossing.
        while index + 1 < len(row) and row[index + 1] < row[index]:
            index += 1
        lag = int(index) + low
        a, b, c = normalized[row_index, lag - 1 : lag + 2]
        denominator = a - 2 * b + c
        shift = 0.5 * (a - c) / denominator if abs(denominator) > 1e-12 else 0.0
        picks[row_index] = lag + float(np.clip(shift, -0.5, 0.5))
    return 1200 * np.log2(rate / picks)


def _traces(audio: Audio, rate: int, start: float, stop: float) -> dict[str, Audio] | None:
    frames = _frames(audio, rate, start, stop)
    if len(frames) < round(MIN_SEGMENT / HOP_SECONDS) // 2:
        return None
    taper = np.hanning(WINDOW)
    power = np.square(np.abs(np.fft.rfft(frames * taper, axis=1)))
    frequencies = np.fft.rfftfreq(WINDOW, 1 / rate)
    useful = (frequencies >= 50) & (frequencies <= 12000)
    band_power = power[:, useful]
    level = 10 * np.log10(np.maximum(band_power.sum(axis=1), 1e-20))
    if float(np.median(level)) - float(np.max(level)) < SILENT_DB or not np.isfinite(level).all():
        return None
    octaves = np.log2(frequencies[useful])
    centroid = 1200 * (band_power @ octaves) / np.maximum(band_power.sum(axis=1), 1e-30)
    pitch = _pitch(frames, rate)
    # Remove octave errors relative to the segment median before measuring vibrato.
    center = float(np.median(pitch))
    pitch = pitch - 1200 * np.round((pitch - center) / 1200)
    outliers = np.abs(pitch - center) > 550
    if outliers.mean() > 0.3:
        pitch = np.full_like(pitch, center)
    elif outliers.any():
        good = np.flatnonzero(~outliers)
        pitch = np.interp(np.arange(len(pitch)), good, pitch[good])
    return {"pitch": pitch, "level": level, "centroid": centroid}


def _high_pass(values: Audio) -> Audio:
    """Remove envelope and filter sweeps with a moving average one lowest-rate cycle long."""
    width = max(3, round(1 / LOW_HZ / HOP_SECONDS) | 1)
    if len(values) <= width:
        index = np.arange(len(values))
        return values - np.polyval(np.polyfit(index, values, 2), index)
    padded = np.pad(values, width // 2, mode="reflect")
    smooth = np.convolve(padded, np.ones(width) / width, mode="valid")
    return values - smooth


def _trace_modulation(segments: list[Audio]) -> TraceModulation:
    size = 4096
    frequencies = np.fft.rfftfreq(size, HOP_SECONDS)
    spectrum = np.zeros(len(frequencies))
    variance = 0.0
    total = 0
    for values in segments:
        detrended = _high_pass(values)
        variance += float(np.sum(detrended**2))
        total += len(values)
        taper = np.hanning(len(values))
        spectrum += np.abs(np.fft.rfft(detrended * taper, size)) ** 2 / max(
            float(np.sum(taper**2)), 1e-30
        )
    depth = float(np.sqrt(variance / max(total, 1)) * 2 * np.sqrt(2))
    inside = (frequencies >= LOW_HZ) & (frequencies <= HIGH_HZ)
    energy = max(float(spectrum[inside].sum()), 1e-30)
    cumulative = np.concatenate([[0.0], np.cumsum(spectrum)])
    step = float(frequencies[1])

    def around(frequency: Audio) -> Audio:
        width = np.maximum(0.25, 0.08 * frequency)
        lo = np.clip(np.ceil((frequency - width) / step), 0, len(spectrum)).astype(int)
        hi = np.clip(np.floor((frequency + width) / step) + 1, 0, len(spectrum)).astype(int)
        return np.asarray(cumulative[hi] - cumulative[lo])

    # Harmonic sum: the fundamental collects its own and weighted overtone energy,
    # which favors the true LFO cycle over its overtones and over half its rate.
    grid = np.arange(LOW_HZ, HIGH_HZ, step / 2)
    salience = around(grid) + 0.5 * sum(around(k * grid) for k in (2, 3, 4))
    rate = float(grid[int(np.argmax(salience))])
    fundamental, second, third = (float(around(np.asarray([k * rate]))[0]) for k in (1, 2, 3))
    periodic = fundamental + second + third + float(around(np.asarray([4 * rate]))[0])
    harmonics = (second / max(fundamental, 1e-30), third / max(fundamental, 1e-30))
    edges = _band_edges(BANDS)
    bands = np.asarray(
        [
            float(spectrum[(frequencies >= lo) & (frequencies < hi)].sum())
            for lo, hi in zip(edges[:-1], edges[1:], strict=True)
        ]
    )
    return TraceModulation(
        depth,
        rate,
        min(1.0, periodic / energy),
        (min(harmonics[0], 4.0), min(harmonics[1], 4.0)),
        np.sqrt(bands / max(float(bands.sum()), 1e-30)),
    )


def held_regions(spans: NoteSpans) -> list[tuple[float, float]]:
    """Sustained gate regions where a note is held long enough to show an LFO."""
    merged: list[tuple[float, float]] = []
    for start, stop in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(stop, merged[-1][1]))
        else:
            merged.append((start, stop))
    return [
        (start + ATTACK_SKIP, stop - RELEASE_SKIP)
        for start, stop in merged
        if stop - start - ATTACK_SKIP - RELEASE_SKIP >= MIN_SEGMENT
    ]


def measure_modulation(audio: Audio, rate: int, spans: NoteSpans) -> ModulationProfile | None:
    """Measure channels-first or mono audio; None when no held note is long enough."""
    mono = np.asarray(audio, dtype=np.float64)
    if mono.ndim == 2:
        mono = mono.mean(axis=0)
    collected: dict[str, list[Audio]] = {name: [] for name in TRACES}
    seconds = 0.0
    for start, stop in held_regions(spans):
        stop = min(stop, len(mono) / rate)
        traces = _traces(mono, rate, start, stop)
        if traces is None:
            continue
        seconds += stop - start
        for name in TRACES:
            collected[name].append(traces[name])
    if not collected["pitch"]:
        return None
    return ModulationProfile(
        {name: _trace_modulation(values) for name, values in collected.items()}, seconds
    )


def modulation_distance(reference: ModulationProfile, candidate: ModulationProfile) -> float:
    """Depth-ratio and depth-weighted spectral-shape distance, averaged over traces."""
    parts = []
    for name in TRACES:
        target, actual = reference.traces[name], candidate.traces[name]
        floor = FLOORS[name]
        depth = abs(np.log((target.depth + floor) / (actual.depth + floor)))
        audible = min(1.0, max(target.depth, actual.depth) / SCALES[name])
        shape = float(np.sqrt(np.sum((target.bands - actual.bands) ** 2) / 2))
        parts.append(min(1.0, depth / np.log(4)) * 0.5 + shape * audible * 0.5)
    return float(np.mean(parts))


def lfo_route_keys(slot: int) -> tuple[str, ...]:
    """Fixed (pitch, wave, timbre, cutoff) and assignable matrix amounts for one LFO row."""
    # Matrix source rows: cycling envelope, envelope, LFO1, LFO2, velocity, wheel, keyboard.
    row = slot + 1
    return (
        *(f"Mx_Dot_{row * 4 + column}" for column in range(4)),
        *(f"Mx_AssignDot_{row * 9 + column}" for column in range(9)),
    )


# Free-running LFO rate (normalized) against measured cycles per second, MiniFreak V 5.1.2.
# 0.45-0.65 measured on LFO1/LFO2 to pitch in three presets (synth-lfo probe/calib3);
# the ends extend the log-linear fit.
RATE_CALIBRATION: tuple[tuple[float, float], ...] = (
    (0.0, 0.218),
    (0.45, 3.51),
    (0.5, 4.80),
    (0.6, 8.89),
    (0.65, 12.07),
    (1.0, 104.0),
)


def rate_hz(value: float) -> float:
    """Measured LFO frequency for a normalized free-running rate."""
    points = np.asarray(RATE_CALIBRATION)
    return float(np.exp(np.interp(value, points[:, 0], np.log(points[:, 1]))))


def rate_value(frequency: float) -> float:
    """Normalized free-running rate for a frequency, clipped to the calibrated range."""
    points = np.asarray(RATE_CALIBRATION)
    return float(np.interp(np.log(max(frequency, 1e-6)), np.log(points[:, 1]), points[:, 0]))
