"""Detect per-band drum attacks before assigning them to the nearest score cell."""

from bisect import bisect_left

import numpy as np
from scipy import ndimage, signal

from .features import RATE, Audio


def percussion_grid(x: Audio, starts: list[float]) -> dict[float, list[int]]:
    result: dict[float, list[int]] = {t: [] for t in starts}
    hop, width = round(0.005 * RATE), 512
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, width // 2), width)[::hop]
    hz = np.fft.rfftfreq(width, 1 / RATE)
    bands = [(hz >= lo) & (hz < hi) for lo, hi in [(20, 145), (170, 2200), (4200, RATE / 2)]]
    bands.extend(
        (hz >= lo) & (hz < hi)
        for lo, hi in [(2800, 4000), (4000, 5500), (5500, 7000), (7000, 8500), (8500, RATE / 2)]
    )
    levels = np.zeros((len(frames), len(bands)))
    for offset in range(0, len(frames), 2048):
        chunk = frames[offset : offset + 2048]
        power = abs(np.fft.rfft(chunk * np.hanning(width))) ** 2 / width**2
        levels[offset : offset + len(chunk)] = np.stack(
            [np.sum(power[:, band], axis=1) for band in bands], axis=1
        )
    db = 10 * np.log10(np.maximum(levels, 1e-10))
    for band, pitch in enumerate((36, 38, 42)):
        level = db[:, band]
        padded = np.r_[np.full(10, -100.0), level]
        floor = ndimage.median_filter(padded, 11, origin=5)
        rise = padded - floor
        peaks = signal.find_peaks(rise, height=5, prominence=4, distance=10)[0] - 10
        if band == 2 and len(db) > 6:
            # Renewed stick attacks can change several high-frequency bands
            # together without dominating the energy of a ringing cymbal.
            smoothed = ndimage.uniform_filter1d(levels[:, 3:], 4, axis=0, mode="nearest")
            high_db = 10 * np.log10(np.maximum(smoothed, 1e-10))
            novelty = np.median(high_db[5:] - high_db[:-5], axis=1)
            renewed = signal.find_peaks(novelty, height=4.5, prominence=4.0, distance=10)[0] + 2
            peaks = np.union1d(peaks, renewed)
        threshold = max(-77.0, float(np.percentile(level, 95)) - 28)
        for i in peaks[peaks >= 0]:
            top = np.max(db[i : i + 5, :3], axis=0)
            if top[band] < threshold or top[band] < np.max(top) - 25:
                continue
            # A kick's upper partials and a snare's body can occupy an adjacent
            # band. Require a substantial independent attack in the body band.
            if band == 1 and (top[1] < top[0] - 5 or top[1] < top[2] - 5):
                continue
            at = i * hop / RATE
            right = bisect_left(starts, at)
            j = min(
                range(max(0, right - 1), min(len(starts), right + 1)),
                key=lambda k: abs(starts[k] - at),
            )
            if pitch not in result[starts[j]]:
                result[starts[j]].append(pitch)
    return result
