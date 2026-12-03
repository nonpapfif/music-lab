"""Continuous pitch evidence on a 110-sample guitar contour clock."""

from dataclasses import dataclass

import numpy as np
from scipy import fft

from .features import RATE, Audio
from .note_model import NoteSpan

HOP = 110


@dataclass(frozen=True)
class Contour:
    times: Audio
    pitch: Audio
    periodicity: Audio
    energy: Audio
    flux: Audio


def _frames(x: Audio, width: int) -> Audio:
    return np.lib.stride_tricks.sliding_window_view(np.pad(x, width // 2), width)[::HOP]


def _track(x: Audio, width: int, low: float, notes: list[NoteSpan]) -> tuple[Audio, Audio]:
    # Zero-padded power spectrum interpolates the linear autocorrelation at quarter-sample lags.
    # Only calculate the energy corrections and cumulative difference in the searched lag range.
    hi = min(2 * width - 2, int(np.ceil(4 * RATE / low)))
    lo = int(4 * RATE / 1500)
    lag = np.arange(hi + 1) // 4
    search = np.arange(lo, hi)
    pitch_blocks, quality_blocks, cost_blocks = [], [], []
    frames = _frames(x, width)
    for offset in range(0, len(frames), 256):
        frame = frames[offset : offset + 256]
        frame = frame - frame.mean(axis=1, keepdims=True)
        spectrum = fft.rfft(frame, 2 * width, axis=1)
        power = abs(spectrum) ** 2
        corr = fft.irfft(power, 8 * width, axis=1)[:, : hi + 1] * 4
        integral = np.concatenate(
            (np.zeros((len(frame), 1)), np.cumsum(frame.astype(np.float64) ** 2, axis=1)),
            axis=1,
        )
        delta = np.maximum(
            integral[:, width - lag] + integral[:, -1:] - integral[:, lag] - 2 * corr, 0
        )
        delta[:, 1:] /= np.maximum(np.cumsum(delta[:, 1:], axis=1) / np.arange(1, hi + 1), 1e-12)
        center = delta[:, lo:hi]
        dip = (center < delta[:, lo - 1 : hi - 1]) & (center <= delta[:, lo + 1 : hi + 1])
        good = dip & (center < 0.2)
        first = np.where(good.any(axis=1), good.argmax(axis=1) + lo, hi)
        cost = np.where(
            dip,
            center + 0.06 * (search - lo) / (hi - lo) + 0.3 * (search > first[:, None] * 1.4),
            np.inf,
        )
        index = np.argpartition(cost, 4, axis=1)[:, :5]
        row = np.arange(len(frame))[:, None]
        chosen = cost[row, index]
        index += lo
        middle = delta[row, index]
        left, right = delta[row, index - 1], delta[row, index + 1]
        correction = np.clip(
            (left - right) / (2 * np.maximum(left + right - 2 * middle, 1e-12)), -0.5, 0.5
        )
        pitch = 69 + 12 * np.log2(4 * RATE / (index + correction) / 440)
        pitch_blocks.append(pitch)
        quality_blocks.append(1 - np.clip(middle, 0, 1))
        cost_blocks.append(chosen)
    p, quality, cost = map(np.concatenate, (pitch_blocks, quality_blocks, cost_blocks))
    for note in notes:
        a = max(0, int((note.start - 0.1) * RATE / HOP))
        b = min(len(p), int((note.end + 0.1) * RATE / HOP) + 1)
        cost[a:b] -= 0.15 * (abs(p[a:b] - note.pitch) <= 4.5)
    local = np.column_stack((cost, np.full(len(p), 0.42)))
    transitions = np.full((len(p) - 1, 6, 6), 0.12)
    transitions[:, 5, 5] = 0
    transitions[:, :5, :5] = np.minimum(0.5, 0.035 * abs(p[1:, None, :] - p[:-1, :, None]))
    scores = local[0]
    back = np.empty((len(p), 6), dtype=np.int8)
    states = np.arange(6)
    for i, transition in enumerate(transitions, 1):
        candidates = scores[:, None] + transition
        back[i] = np.argmin(candidates, axis=0)
        scores = candidates[back[i], states] + local[i]
    path = np.empty(len(p), dtype=np.int64)
    path[-1] = scores.argmin()
    for i in range(len(p) - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    selected = np.minimum(path, 4)
    return (
        np.where(path < 5, p[np.arange(len(p)), selected], np.nan),
        np.where(path < 5, quality[np.arange(len(p)), selected], 0),
    )


def contour(x: Audio, notes: list[NoteSpan] | None = None, *, short_window: bool = True) -> Contour:
    x = np.asarray(x, dtype=np.float32)
    pitch, periodicity = _track(x, 1024, 70, notes or [])
    if short_window:
        short, quality = _track(x, 512, 150, notes or [])
        refine = (pitch >= 52) & (abs(pitch - short) < 1)
        pitch, periodicity = np.where(refine, short, pitch), np.where(refine, quality, periodicity)
    frames = _frames(x, 256)
    energy = np.sqrt(np.mean(frames**2, axis=1))
    spectrum = np.log1p(200 * abs(fft.rfft(frames * np.hanning(256), axis=1)))
    flux = np.r_[0.0, np.maximum(np.diff(spectrum, axis=0), 0).sum(axis=1)]
    silent = energy < max(1e-8, float(energy.max()) * 0.0001)
    pitch[silent], periodicity[silent] = np.nan, 0
    return Contour(np.arange(len(pitch)) * HOP / RATE, pitch, periodicity, energy, flux)
