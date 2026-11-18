"""Estimate a beat grid from spectral flux and local onset alignment."""

from typing import Any

import numpy as np
from scipy import signal

from .features import HOP, RATE, Audio, _onsets


def _grid(
    x: Audio, bpm: float | None, meter: int, first_downbeat: float | None
) -> tuple[float, list[float], list[dict[str, float]], str, dict[str, Any]]:
    env = _onsets(x)
    centered = env - env.mean()
    ac = signal.correlate(centered, centered, method="fft", mode="full")[len(env) - 1 :]
    lags = signal.find_peaks(ac)[0]
    peaks = sorted(
        (int(i) for i in lags if 55 <= 60 * RATE / HOP / i <= 200 and ac[i] > 0),
        key=lambda i: -ac[i],
    )
    candidates = [
        {
            "bpm": round(60 * RATE / HOP / i, 2),
            "correlation": round(float(ac[i] / max(ac[0], 1e-12)), 3),
        }
        for i in peaks[:5]
    ]
    reliable = bool(candidates and candidates[0]["correlation"] > 0.17)
    tempo = bpm or (candidates[0]["bpm"] if reliable else 120.0)
    spacing = 60 / tempo
    seconds = len(x) / RATE
    downbeat = downbeat_candidate(x, env, spacing, meter, first_downbeat)
    times = [downbeat["seconds"]]
    while times[-1] + spacing < seconds - 0.02:
        prediction = times[-1] + spacing
        if reliable and bpm is None:
            lo = max(0, int((prediction - spacing * 0.12) * RATE / HOP))
            hi = min(len(env), int((prediction + spacing * 0.12) * RATE / HOP) + 1)
            if hi > lo and np.max(env[lo:hi]) > np.percentile(env[lo:hi], 50) * 1.5:
                observed = (lo + np.argmax(env[lo:hi])) * HOP / RATE
                prediction += 0.65 * (observed - prediction)
                spacing = 0.90 * spacing + 0.10 * (prediction - times[-1])
        if prediction >= seconds - 0.005:
            break
        times.append(float(prediction))
    return (
        tempo,
        times,
        candidates,
        ("user" if bpm else "onset" if reliable else "fallback"),
        downbeat,
    )


def downbeat_candidate(
    x: Audio, flux: Audio, spacing: float, meter: int, override: float | None
) -> dict[str, Any]:
    seconds = len(x) / RATE
    if override is not None and (not np.isfinite(override) or not 0 <= override < seconds):
        raise ValueError("first_downbeat must be a finite source timestamp before the end")
    block = max(1, round(RATE * 0.005))
    frames = np.pad(x, (0, (-len(x)) % block)).reshape(-1, block)
    level = np.sqrt(np.mean(frames**2, axis=1))
    active = np.flatnonzero(level > max(0.0006, 0.015 * float(np.max(level))))
    first = float(active[0] * block / RATE) if len(active) else 0.0
    first = 0.0 if first < 0.03 else first
    anchor = first
    peaks = signal.find_peaks(flux, distance=max(1, round(0.12 * spacing * RATE / HOP)))[0]
    peaks = peaks[
        (peaks * HOP / RATE < first + min(18, spacing * 32)) & (flux[peaks] > np.max(flux) * 0.09)
    ]
    if len(peaks) >= 5:
        # Fold onset times into a beat. A half-beat pickup may precede that phase.
        times = peaks * HOP / RATE + 0.008
        phase = np.mod(times - first, spacing)
        offsets = np.linspace(0, spacing, 96, endpoint=False)
        dist = abs((phase[:, None] - offsets[None, :] + spacing / 2) % spacing - spacing / 2)
        votes = np.sum(
            np.minimum(flux[peaks], np.median(flux[peaks]) * 1.8)[:, None]
            * np.exp(-0.5 * (dist / (spacing * 0.075)) ** 2),
            axis=0,
        )
        delta = float(offsets[int(np.argmax(votes))])
        if min(delta, spacing - delta) > 0.095 * spacing:
            anchor += delta
    times = np.arange(anchor, seconds, spacing)[: meter * 12]
    accent: list[float] = []
    for t in times:
        i = round(t * RATE / HOP)
        flux_slice = flux[max(0, i - 3) : i + 5]
        clip = x[round(t * RATE) : round((t + 0.11) * RATE)]
        if len(clip) < 32 or not len(flux_slice):
            accent.append(0.0)
            continue
        freq = np.fft.rfftfreq(len(clip), 1 / RATE)
        spectrum = abs(np.fft.rfft(clip * np.hanning(len(clip)))) ** 2
        low = np.sqrt(float(np.sum(spectrum[freq < 160]))) / len(clip)
        accent.append(float(np.max(flux_slice)) + 3 * low)
    candidates = [(i, float(np.median(accent[i::meter]))) for i in range(min(meter, len(accent)))]
    ordered = sorted(candidates, key=lambda item: -item[1])
    contrast = (
        (ordered[0][1] - ordered[1][1]) / max(1e-6, ordered[0][1]) if len(ordered) > 1 else 0.0
    )
    reliable = len(accent) >= meter * 3 and contrast >= 0.30
    index = ordered[0][0] if reliable else 0
    chosen = min(anchor + index * spacing, seconds - 1 / RATE)
    return {
        "seconds": float(override if override is not None else chosen),
        "first_activity_seconds": round(first, 5),
        "method": "user"
        if override is not None
        else "repeated_meter_accents"
        if reliable
        else "onset_phase_candidate"
        if len(active)
        else "silence_default",
        "confidence": 1.0
        if override is not None
        else round(min(0.9, 0.4 + contrast * 0.5), 3)
        if reliable
        else 0.25
        if len(active)
        else 0.0,
        "uncertain": override is None and not reliable,
        "candidates": [
            {"seconds": round(anchor + i * spacing, 5), "median_accent": round(strength, 4)}
            for i, strength in ordered
        ],
    }


def _prefix_grid(start: float, end: float, step: float) -> list[float]:
    points = np.arange(end - step, start + 0.00001, -step)
    return [float(start), *map(float, points[::-1])]


def source_timeline(
    x: Audio,
    beats: list[float],
    tempo: float,
    meter: int,
    info: dict[str, Any],
    steps_per_beat: int = 2,
) -> list[dict[str, Any]]:
    spacing = 60 / tempo
    seconds = len(x) / RATE
    anchor = beats[0]
    timeline: list[dict[str, Any]] = []
    if anchor > 0:
        boundaries = sorted(t for t in np.arange(anchor, 0, -spacing * meter) if t > 0.00001)
        for start, end in zip([0.0, *boundaries[:-1]], boundaries):
            kind = "preroll" if end <= info["first_activity_seconds"] + 0.015 else "pickup"
            timeline.append(
                {
                    "bar": len(timeline) + 1,
                    "kind": kind,
                    "start": float(start),
                    "end": float(end),
                    "beats": _prefix_grid(start, end, spacing),
                    "cell_starts": _prefix_grid(start, end, spacing / steps_per_beat),
                }
            )
    intervals = np.diff(beats)
    for i in range(0, len(beats), meter):
        end = beats[i + meter] if i + meter < len(beats) else seconds
        starts: list[float] = []
        local = beats[i : i + meter]
        for j, t in enumerate(local, i):
            step = (
                intervals[j] if j < len(intervals) else intervals[-1] if len(intervals) else spacing
            )
            starts.append(t)
            for subdivision in range(1, steps_per_beat):
                cell = t + step * subdivision / steps_per_beat
                if cell < end - 1e-7:
                    starts.append(float(cell))
        timeline.append(
            {
                "bar": len(timeline) + 1,
                "kind": "measure",
                "start": local[0],
                "end": end,
                "beats": local,
                "cell_starts": starts,
            }
        )
    return timeline
