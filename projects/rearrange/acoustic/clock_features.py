"""Signal measurements for the 22.05 kHz mono analysis clock."""

import math

import numpy as np
from numpy.typing import NDArray

Audio = NDArray[np.float64]
RATE = 22050
HOP = 220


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
