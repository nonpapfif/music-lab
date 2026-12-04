"""Noise-resistant periodicity and local beat timing for live recordings."""

import numpy as np
from scipy import ndimage, signal

from .clock_features import HOP, RATE, Audio, _onsets
from .live_rhythm import Grid, has_activity
from .rhythm import downbeat_candidate

BANDS = ((35, 120), (120, 280), (280, 700), (700, 1600), (1600, 3800), (3800, 10000))


def _features(x: Audio) -> Audio:
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (1024, 1024)), 2048)[::HOP]
    spec = np.empty((len(frames), 1025), dtype=np.float64)
    window = np.hanning(2048)
    for start in range(0, len(frames), 2048):
        part = frames[start : start + 2048]
        spec[start : start + len(part)] = abs(np.fft.rfft(part * window))
    freq = np.fft.rfftfreq(2048, 1 / RATE)
    features = []
    for a, b in BANDS:
        band = spec[:, (freq >= a) & (freq < b)]
        scale = np.quantile(band, 0.75, axis=0)
        band = np.log1p(band / np.maximum(scale, 1e-6))
        previous = ndimage.maximum_filter1d(band, size=3, axis=1)
        flux = np.r_[0.0, np.maximum(0, band[1:] - previous[:-1]).mean(axis=1)]
        flux = np.maximum(0, flux - ndimage.median_filter(flux, size=21))
        features.append(np.minimum(flux / max(float(np.quantile(flux, 0.9)), 1e-8), 3))
    return np.asarray(features)


def _track(env: Audio, lag: int) -> list[float]:
    # Dynamic programming on locally varying intervals around the supported period.
    widths = np.arange(max(2, int(lag * 0.68)), round(lag * 1.35) + 1)
    transition = -12 * np.log(widths / lag) ** 2
    scores = np.zeros(len(env))
    back = np.full(len(env), -1, dtype=int)
    for i in range(len(env)):
        valid = widths <= i
        if valid.any():
            previous = i - widths[valid]
            candidates = scores[previous] + transition[valid]
            j = int(np.argmax(candidates))
            if candidates[j] > 0:
                scores[i] = candidates[j]
                back[i] = previous[j]
        scores[i] += env[i] - 0.1
    i = len(env) - lag + int(np.argmax(scores[-lag:]))
    tracks = []
    while i >= 0:
        tracks.append(i * HOP / RATE)
        i = int(back[i])
    return tracks[::-1]


def robust_grid(x: Audio, meter: int) -> Grid | None:
    if not has_activity(x):
        return None
    features = _features(x)
    acs = []
    for row in features:
        z = row - row.mean()
        c = signal.correlate(z, z, method="fft")[len(z) - 1 :]
        acs.append(c / max(float(c[0]), 1e-10))
    ac = np.average(acs, axis=0, weights=[3, 2, 1, 1, 1, 1])
    lags = np.arange(round(60 * RATE / HOP / 220), round(60 * RATE / HOP / 55) + 1)
    lags = lags[lags * 2 < len(ac)]
    values = (ac[lags] + 0.5 * ac[lags * 2]) * np.exp(
        -0.5 * (np.log2(60 * RATE / HOP / lags / 115) / 0.9) ** 2
    )
    if np.max(values) < 0.075:
        return None
    lag = int(lags[np.argmax(values)])
    env = np.average(features, axis=0, weights=[2, 2, 1, 1, 1, 1])
    beats = np.asarray(_track(env, lag))
    # Last frame can lie at the exact audio end.
    beats = beats[beats < len(x) / RATE]
    if len(beats) < max(8, 2 * meter) or beats[-1] - beats[0] < 0.75 * len(x) / RATE:
        return None
    tempo = 60 / float(np.median(np.diff(beats)))
    if not 55 <= tempo <= 300:
        return None
    downbeat = downbeat_candidate(x, _onsets(x), 60 / tempo, meter, None)
    phase = int(np.argmin(abs(beats[:meter] - downbeat["seconds"])))
    downbeat.update(
        seconds=float(beats[phase]),
        method="robust_onset_phase_candidate",
        uncertain=True,
        confidence=0.25,
        observed_pickup_beats=beats[:phase].tolist(),
    )
    return (
        tempo,
        beats[phase:].tolist(),
        [{"bpm": tempo, "correlation": float(ac[lag])}],
        "live-onset",
        downbeat,
    )
