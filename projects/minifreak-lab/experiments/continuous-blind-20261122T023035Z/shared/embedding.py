"""Compact chronological stereo features for synthetic examples and target search."""

import numpy as np

from core import RATE

WINDOWS = (1024, 4096)
SPECTRA = []
for size in WINDOWS:
    centers = np.geomspace(32, RATE / 2, 65)
    bins = np.unique(np.minimum(size // 2, np.r_[0, centers * size / RATE].astype(int)))
    SPECTRA.append((size, np.hanning(size).astype(np.float32), bins))

ENVELOPE_HOP = 1200


def extract(audio):
    if float(np.max(np.abs(audio))) < 1e-7:
        return None
    middle = audio.mean(axis=0)
    side = (audio[0] - audio[1]) * 0.5
    power = np.square(audio).mean(axis=0)
    count = len(power) // ENVELOPE_HOP
    envelope = np.sqrt(power[:count * ENVELOPE_HOP].reshape(count, ENVELOPE_HOP).mean(axis=1))
    scale = max(1e-7, float(np.max(envelope)))
    env = np.sqrt(np.clip(envelope / scale, 0, 1)).astype(np.float32)
    parts = [0.43 * env / np.sqrt(count)]
    points = np.arange(0.0, len(power) / RATE, 0.075)
    for size, window, bins in SPECTRA:
        padded = np.pad(audio, ((0, 0), (size // 2, size)))
        indices = (points * RATE).astype(np.intp)
        frames = np.lib.stride_tricks.sliding_window_view(padded, size, axis=1)[:, indices]
        energy = np.abs(np.fft.rfft(frames * window, axis=-1)) ** 2
        bands = np.add.reduceat(energy.mean(axis=0), bins, axis=-1)
        total = bands.sum(axis=-1)
        normalized = np.sqrt(bands / np.maximum(total[:, None], 1e-25))
        strength = np.sqrt(np.clip(np.interp(points, np.arange(count) * 0.025, env), 0, 1))
        parts.append((0.60 * normalized * strength[:, None] / np.sqrt(len(points))).ravel())
    mid_power = np.square(middle[:count * ENVELOPE_HOP]).reshape(count, ENVELOPE_HOP).mean(axis=1)
    side_power = np.square(side[:count * ENVELOPE_HOP]).reshape(count, ENVELOPE_HOP).mean(axis=1)
    width = np.sqrt(side_power / np.maximum(mid_power + side_power, 1e-20))
    parts.append(0.16 * width * env / np.sqrt(count))
    return np.concatenate(parts).astype(np.float32)
