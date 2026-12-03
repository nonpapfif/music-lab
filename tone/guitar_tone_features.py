"""Level-invariant timbre statistics for comparing different guitar performances."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from guitar_fx import Audio

RATE = 48000
GROUPS = ("envelope", "texture", "dynamics", "modulation", "space")
Profile = dict[str, NDArray[np.float64]]


def _db(power: np.ndarray) -> np.ndarray:
    return np.asarray(10 * np.log10(np.maximum(power, 1e-12)))


def profile(audio: Audio) -> Profile:
    """Compare distributions, not frame correspondence or waveform phase."""
    if audio.ndim != 2 or audio.shape[0] not in (1, 2):
        raise ValueError("Expected mono/stereo channels-first audio")
    if audio.shape[1] < RATE or not np.isfinite(audio).all():
        raise ValueError("Need >=1 second of finite audio")
    energy = float(np.mean(audio**2))
    if energy < 1e-10:
        raise ValueError("Silent guitar")
    x = audio.mean(axis=0)
    if np.mean(x**2) < energy * .01:
        x = audio[0]
    x = x / np.sqrt(np.mean(x**2))
    envelope: list[float] = []
    texture: list[float] = []
    edges = np.array([80, 140, 220, 350, 550, 850, 1300, 2000, 3000, 4500,
                      6500, 9500, 14000])
    for n in (2048, 8192):
        hop = 480 if n == 2048 else 1920
        frames = np.lib.stride_tricks.sliding_window_view(x, n)[::hop]
        power = np.abs(np.fft.rfft(frames * np.hanning(n), axis=1))**2
        level = _db(np.mean(frames**2, axis=1))
        active = level > max(np.max(level)-32, -45)
        total = power.sum(axis=1)
        freq = np.fft.rfftfreq(n, 1/RATE)
        bins = np.array([power[:, (freq >= lo) & (freq < hi)].sum(axis=1)
                         for lo, hi in zip(edges[:-1], edges[1:], strict=True)]).T
        relative = np.maximum(_db(bins / np.maximum(total[:, None], 1e-12)), -65)
        # Averaged spectral envelope and frame distributions downweight note identity.
        envelope.extend(np.maximum(_db(bins[active].sum(axis=0)/total[active].sum()), -65)/10)
        envelope.extend(np.median(relative[active], axis=0)/10)
        # Band contrast at quiet/loud levels measures saturation-induced spectral change.
        qlo, qhi = np.quantile(level[active], [.35, .65])
        lo, hi = active & (level <= qlo), active & (level >= qhi)
        texture.extend((np.median(relative[hi], axis=0)-np.median(relative[lo], axis=0))/12)
        # Spectral crest and flatness are harmonic/noise proxies, not THD measurements.
        for start, end in ((200, 1200), (1200, 3500), (3500, 9000)):
            band = power[:, (freq >= start) & (freq < end)]
            flatness = _db(np.exp(np.mean(np.log(np.maximum(band, 1e-12)), axis=1))
                           / np.maximum(band.mean(axis=1), 1e-12))
            texture.extend(np.quantile(flatness[active], [.2, .5, .8])/18)
    frames = np.lib.stride_tricks.sliding_window_view(x, 960)[::480]
    levels = _db(np.mean(frames**2, axis=1))
    active = levels > max(float(levels.max())-34, -45)
    dynamic = list(np.quantile(levels[active], [.1, .25, .5, .75, .9, .98])/12)
    dynamic += [float(np.quantile(np.abs(x), .999))/4,
                float(np.mean(np.abs(x) < .1))*2,
                float(np.mean(np.abs(x) > 2))*3]
    level = np.maximum(levels, -55)
    # Envelope modulation power in octave-like frequency ranges.
    modulation_power = abs(np.fft.rfft((level-level.mean())*np.hanning(len(level))))**2
    rates = np.fft.rfftfreq(len(level), .01)
    modulation = []
    for lo_f, hi_f in ((.25, 1), (1, 2), (2, 4), (4, 7), (7, 14)):
        modulation.append(float(np.sqrt(modulation_power[(rates >= lo_f) &
                                                         (rates < hi_f)].sum()
                                        / max(float(modulation_power[1:].sum()), 1e-12))))
    # Whitened echo autocorrelation, short reflection and late-tail statistics.
    diff = np.diff(x)
    length = 1 << (2*len(diff)-1).bit_length()
    corr = np.fft.irfft(abs(np.fft.rfft(diff, length))**2)
    corr /= max(float(corr[0]), 1e-12)
    space = [float(np.sqrt(np.mean((audio[0]-audio[-1])**2)/(4*energy)))*2]
    for lo_ms, hi_ms in ((2, 10), (10, 40), (40, 80), (80, 160), (160, 300),
                         (300, 500), (500, 750)):
        part = corr[round(lo_ms*RATE/1000):round(hi_ms*RATE/1000)]
        space.extend([float(np.max(part))*3, float(np.sqrt(np.mean(part**2)))*10])
    # Decays following natural level peaks, without needing the same phrase timing.
    peaks = np.flatnonzero((level[1:-1] >= level[:-2]) & (level[1:-1] > level[2:]) &
                           (level[1:-1] > -10))+1
    for lag in (5, 15, 30, 60):
        valid = peaks[peaks+lag < len(level)]
        space.append(float(np.median(level[valid+lag]-level[valid]))/15 if valid.size else 0.)
    space.extend([float(np.mean(level < -25))*2,
                  float(np.quantile(level, .05))/25])
    return {key: np.asarray(value, np.float64) for key, value in zip(
        GROUPS, (envelope, texture, dynamic, modulation, space), strict=True)}


def distance(a: Profile, b: Profile, weights: tuple[float, ...]) -> float:
    """Group-normalized absolute distance, so feature count does not set importance."""
    return float(np.average([np.mean(np.abs(a[key]-b[key])) for key in GROUPS], weights=weights))
