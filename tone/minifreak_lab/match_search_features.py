"""Phase-tolerant acoustic descriptors for preset retrieval, not reload validation."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .match_features import Audio, PhraseFeatures, distance


@dataclass(frozen=True)
class SearchProfile:
    pools: tuple[Audio, ...]
    broad: tuple[Audio, ...]
    cepstra: Audio
    motion: Audio
    envelope: Audio
    stereo: Audio | None


def _pool(power: Audio, level: Audio) -> Audio:
    weighted = power * level[:, None]
    summed = weighted.sum(axis=0)
    return np.sqrt(summed / max(float(summed.sum()), 1e-30))


def _segments(power: Audio, level: Audio, count: int) -> Audio:
    if len(level) < count:
        count = len(level)
    return np.stack(
        [
            _pool(p, w)
            for p, w in zip(np.array_split(power, count), np.array_split(level, count), strict=True)
        ]
    )


@lru_cache(maxsize=32)
def _cosine_grid(bands: int) -> Audio:
    # Remove overall energy (coefficient zero). This is a log-band cepstrum, not MFCC.
    return np.cos(np.pi / bands * (np.arange(bands) + 0.5) * np.arange(1, 13)[:, None])


def _average(values: Audio, weights: Audio) -> float:
    return float(np.sum(values * weights) / max(float(weights.sum()), 1e-30))


def _motion(values: Audio, weight: Audio) -> Audio:
    """Summarize phase-independent modulation and short-term change."""
    avg = _average(values, weight)
    centered = (values - avg) * np.sqrt(weight)
    norm = max(float(np.sqrt(np.mean(weight))), 1e-9)
    fluctuation = float(np.sqrt(np.mean(centered**2))) / norm
    change = (
        _average(np.abs(np.diff(values)), np.minimum(weight[:-1], weight[1:]))
        if len(values) > 1
        else 0.0
    )
    # A smooth modulation-energy distribution is less sensitive to LFO phase
    # than sample-aligned comparisons. Four equal bands exclude DC.
    fft = np.abs(np.fft.rfft(centered * np.hanning(len(centered)))) ** 2
    bands = np.asarray([float(part.sum()) for part in np.array_split(fft[1:], 4)])
    bands /= max(float(bands.sum()), 1e-30)
    return np.concatenate(
        (np.asarray([avg, fluctuation, change]), np.sqrt(bands) * min(1, fluctuation * 4))
    )


def measure_search(features: PhraseFeatures) -> SearchProfile:
    """Extract pooled spectrum, broad timbre, filter and envelope motion."""
    pools, broad = [], []
    for distribution, level in features.spectrum:
        power = distribution**2
        pools.append(_segments(power, level, 8))
        # Group adjacent log-frequency bins; preserves broad harmonic balance
        # when separation or detuning displaces a narrow peak.
        broad_power = np.add.reduceat(power, np.arange(0, power.shape[1], 4), axis=1)
        broad.append(_segments(broad_power, level, 4))
    spectrum, level = features.spectrum[1]
    power = spectrum**2
    coordinates = np.linspace(0, 1, power.shape[1])
    brightness = power @ coordinates
    bandwidth = np.sqrt(np.maximum(0, power @ (coordinates**2) - brightness**2))
    cepstra = np.log(np.maximum(power, 1e-5)) @ _cosine_grid(power.shape[1]).T
    cepstral_mean = np.sum(cepstra * level[:, None], axis=0) / max(float(level.sum()), 1e-30)
    cepstral_mean /= power.shape[1]
    motion = np.r_[
        _motion(brightness, level),
        _motion(bandwidth, level),
        _motion(level, np.ones_like(level)),
    ]
    envelope = np.r_[
        np.asarray([np.mean(part) for part in np.array_split(level, min(len(level), 12))]),
        np.mean(features.attack),
        np.mean(features.release),
        np.mean(features.tails),
    ]
    stereo = None
    if features.stereo is not None:
        width, balance, weight = features.stereo
        stereo = np.r_[_motion(width, weight)[:3], _motion(balance, weight)[:3]]
    return SearchProfile(tuple(pools), tuple(broad), cepstral_mean, motion, envelope, stereo)


def _hellinger(left: tuple[Audio, ...], right: tuple[Audio, ...]) -> float:
    return float(
        np.mean(
            [
                np.sqrt(np.sum((a - b) ** 2, axis=-1) / 2).mean()
                for a, b in zip(left, right, strict=True)
            ]
        )
    )


def shared_activity_distance(reference: PhraseFeatures, candidate: PhraseFeatures) -> float:
    """Compare spectra when both clips are active, excluding accompaniment-only gaps."""
    values = []
    for (t, tl), (a, al) in zip(reference.spectrum, candidate.spectrum, strict=True):
        weight = np.minimum(tl, al)
        shape = np.sqrt(np.square(t - a).sum(axis=1) / 2)
        values.append(_average(shape, weight) if weight.sum() > 1e-9 else 1.0)
    return float(np.mean(values))


FACTORY_RANKING_METHOD = "shared_spectral_activity_v1"
FACTORY_RANKING_WEIGHTS = {"baseline": 0.5, "shared": 0.5}


def factory_ranking_score(
    reference: PhraseFeatures, candidate: PhraseFeatures, baseline_score: float
) -> float:
    """Mix the original distance with the shared-active spectrum for retrieval only."""
    return FACTORY_RANKING_WEIGHTS["baseline"] * baseline_score + FACTORY_RANKING_WEIGHTS[
        "shared"
    ] * shared_activity_distance(reference, candidate)


def _coverage_distance(reference: PhraseFeatures, candidate: PhraseFeatures) -> float:
    """Measure expected spectral bands without penalizing every extra residual band."""
    values = []
    for (t, tl), (a, al) in zip(reference.spectrum, candidate.spectrum, strict=True):
        target, actual = t**2, a**2
        # Peak tracking is tolerant to an adjacent log-frequency band's displacement.
        neighbor = np.maximum(
            np.pad(target[:, :-1], ((0, 0), (1, 0))),
            np.pad(target[:, 1:], ((0, 0), (0, 1))),
        )
        target = np.maximum(target, 0.5 * neighbor)
        expected = np.maximum(actual, 1e-10)
        shortfall = np.maximum(0, np.log(expected / np.maximum(target, 1e-10)))
        error = (actual * np.minimum(shortfall, 8)).sum(axis=1) / 8
        weight = np.minimum(tl, al)
        values.append(_average(error, weight) if weight.sum() > 1e-9 else 1.0)
    return float(np.mean(values))


def search_components(
    reference: PhraseFeatures,
    candidate: PhraseFeatures,
    target: SearchProfile,
    actual: SearchProfile,
) -> dict[str, float]:
    """Return separately inspectable acoustic distances, all lower-is-closer."""
    base = distance(reference, candidate)
    components: dict[str, float] = {
        "baseline": float(base["score"]),
        "shared": shared_activity_distance(reference, candidate),
        "coverage": _coverage_distance(reference, candidate),
        "pooled": _hellinger(target.pools, actual.pools),
        "broad": _hellinger(target.broad, actual.broad),
        "cepstral": float(np.mean(np.abs(target.cepstra - actual.cepstra))),
        "motion": float(np.mean(np.abs(target.motion - actual.motion))),
        "envelope": float(np.mean(np.abs(target.envelope - actual.envelope))),
    }
    if target.stereo is not None and actual.stereo is not None:
        components["width"] = float(np.mean(np.abs(target.stereo - actual.stereo)))
    return components


def classify_sound(
    components: dict[str, dict[str, float]], labels: dict[str, str]
) -> dict[str, float]:
    """Estimate class distances from independent broad timbre and motion features.

    Equal-size nearest-neighbor groups avoid favoring classes merely because
    the factory selection includes more examples of them. Smaller is better.
    """
    groups: dict[str, list[float]] = {}
    for key, values in components.items():
        morphology = (
            0.55 * values["broad"]
            + 0.2 * values["cepstral"]
            + 0.15 * values["envelope"]
            + 0.1 * values["motion"]
        )
        groups.setdefault(labels[key], []).append(morphology)
    return {label: float(np.mean(sorted(values)[:2])) for label, values in groups.items()}
