"""Paired, level-matched measurements for QC/plugin reamp comparisons."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

RATE = 48_000
EPS = 1e-12
Audio = NDArray[np.float64]


def mono(audio: NDArray[np.floating]) -> Audio:
    result = np.asarray(audio, dtype=np.float64).squeeze()
    if result.ndim != 1 or not len(result) or not np.isfinite(result).all():
        raise ValueError("Expected finite mono samples")
    return result


def rms(x: Audio) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def db(x: float) -> float:
    return 20.0 * math.log10(max(x, EPS))


def loopback(dry: Audio, wet: Audio, max_lag: int = 4800) -> dict[str, float | int]:
    """Find a signed sample lag on a bypass marker; no nonlinear alignment assumption."""
    x, y = mono(dry), mono(wet)
    if max_lag < 1 or min(len(x), len(y)) <= 4 * max_lag:
        raise ValueError("Need enough samples for the requested lag range")
    size = 1 << (len(x) + len(y) - 2).bit_length()
    corr = np.fft.irfft(np.fft.rfft(y, size) * np.conj(np.fft.rfft(x, size)), size)
    lags = np.arange(-max_lag, max_lag + 1)
    lag = int(lags[np.argmax(np.abs(corr[lags % size]))])
    # Restrict both signals to the overlapping source samples.
    a, b = aligned(x, y, lag)
    if rms(a) < EPS or rms(b) < EPS:
        raise ValueError("Silent bypass calibration")
    coherence = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return dict(latency_frames=lag, gain_db=db(rms(b) / rms(a)),
                correlation=coherence, peak_dbfs=db(float(np.abs(b).max())))


def aligned(x: Audio, y: Audio, lag: int) -> tuple[Audio, Audio]:
    a = x[max(0, -lag):]
    b = y[max(0, lag):]
    common = min(len(a), len(b))
    if common <= 0:
        raise ValueError("No overlapping audio after lag correction")
    return a[:common], b[:common]


def _frames(x: Audio, n: int, hop: int) -> Audio:
    if len(x) < n:
        raise ValueError("Not enough audio for frame measurements")
    return np.lib.stride_tricks.sliding_window_view(x, n)[::hop]


def _spectral_bands(x: Audio) -> Audio:
    n = 4096
    frames = _frames(x, n, n // 2)
    power = np.mean(np.abs(np.fft.rfft(frames * np.hanning(n), axis=1))**2, axis=0)
    freqs = np.fft.rfftfreq(n, 1.0 / RATE)
    boundaries = np.geomspace(80, 12_000, 25)
    return np.array([np.sqrt(np.sum(power[(freqs >= lower) & (freqs < upper)]))
                     for lower, upper in zip(boundaries[:-1], boundaries[1:], strict=True)])


def compare(qc: Audio, au: Audio, lag: int = 0) -> dict[str, float]:
    """Compare QC and AU with a known fixed latency difference and no gain optimization."""
    x, y = aligned(mono(au), mono(qc), lag)
    a, b = rms(x), rms(y)
    if min(a, b) < EPS:
        raise ValueError("Cannot compare silent audio")
    gain_difference = db(b/a)
    x, y = x/a, y/b
    spec_x, spec_y = _spectral_bands(x), _spectral_bands(y)
    # Shared 60 dB relative floor keeps near-empty bands from dominating.
    floor = 0.001 * max(float(spec_x.max()), float(spec_y.max()), EPS)
    spectral = np.abs(20*np.log10(np.maximum(spec_x, floor) / np.maximum(spec_y, floor)))
    env_x = np.sqrt(np.mean(_frames(x, 960, 480)**2, axis=1))
    env_y = np.sqrt(np.mean(_frames(y, 960, 480)**2, axis=1))
    active = np.maximum(env_x, env_y) >= .01
    if not active.any():
        raise ValueError("Cannot find active windows")
    dynamics = np.abs(20*np.log10(np.maximum(env_x[active], .001) /
                                  np.maximum(env_y[active], .001)))
    return dict(
        gain_difference_db=gain_difference,
        spectral_band_mae_db=float(spectral.mean()),
        dynamics_envelope_mae_db=float(dynamics.mean()),
        crest_difference_db=db(float(np.abs(y).max()))-db(float(np.abs(x).max())),
    )


def harmonics(x: Audio, hz: float = 110.0, order: int = 10) -> dict[str, float]:
    """Compute harmonic distortion from a steady single-tone segment, not polyphonic DI."""
    x = mono(x)
    if len(x) < RATE // 2 or hz <= 0 or order < 2 or hz * order >= RATE / 2:
        raise ValueError("Invalid sine probe")
    if rms(x) < EPS:
        raise ValueError("Silent sine probe")
    n = len(x)
    windowed = (x - x.mean()) * np.hanning(n)
    spectrum = np.abs(np.fft.rfft(windowed))**2
    bins = [int(round(hz*i*n/RATE)) for i in range(1, order + 1)]
    powers = [float(spectrum[max(1, k-2):k+3].sum()) for k in bins]
    if powers[0] <= EPS:
        raise ValueError("No detectable fundamental")
    result = {f"h{i}_dbc": db(math.sqrt(p/powers[0]))
              for i, p in enumerate(powers[1:], 2)}
    result["thd_db"] = db(math.sqrt(sum(powers[1:])/powers[0]))
    result["output_rms_dbfs"] = db(rms(x))
    return result
