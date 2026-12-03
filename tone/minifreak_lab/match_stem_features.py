"""Noise-floor-aware spectral features for aligned, separated synth references."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .match_features import (
    FFT_SIZES,
    Audio,
    NoteSpans,
    PhraseFeatures,
    _gate_regions,
    distance,
    measure,
)
from .match_search_features import shared_activity_distance

ROUTE_STEMS = {
    "bass": ("synth", "keys", "bass"),
    "brass": ("synth", "keys", "brass"),
    "ep": ("synth", "keys", "digital-piano", "piano"),
    "keys": ("synth", "keys", "digital-piano", "piano", "organ"),
    "lead": ("synth", "keys"),
    "organ": ("synth", "keys", "organ"),
    "pad": ("synth", "keys", "strings", "bowed_strings"),
    "pluck": ("synth", "keys", "bells", "digital-piano", "piano"),
    "strings": ("synth", "keys", "strings", "bowed_strings"),
}
GENERAL_STEMS = (
    "synth",
    "keys",
    "digital-piano",
    "piano",
    "organ",
    "brass",
    "strings",
    "bowed_strings",
    "bells",
)


@dataclass(frozen=True)
class StemProfile:
    spectral_power: tuple[Audio, ...]
    levels: tuple[Audio, ...]
    active: tuple[Audio, ...]
    embedding: Audio


def route_audio(stems: Mapping[str, Audio], label: str) -> Audio:
    """Sum available compatible outputs; do not guess missing stems or alter saved audio."""
    names = GENERAL_STEMS if label == "general" else ROUTE_STEMS.get(label, ("synth",))
    available = [stems[name] for name in names if name in stems]
    if not available:
        raise ValueError(f"No audio available for route {label}")
    return np.sum(np.stack(available), axis=0)


def _gate_weights(count: int, rate: int, window: int, spans: NoteSpans) -> Audio:
    hop = max(window // 4, round(rate * 0.010))
    times = np.arange(count) * hop / rate
    weight = np.zeros(count)
    for start, stop in _gate_regions(spans):
        # Include attack and a bounded release without overweighting separator tails.
        weight = np.maximum(weight, ((times >= start) & (times <= stop + 0.15)) * 1.0)
    return weight


def _clean_spectrum(
    distribution: Audio,
    level: Audio,
    gate: Audio,
    *,
    noisy: bool,
) -> tuple[Audio, Audio]:
    power = distribution**2 * level[:, None] ** 2
    if noisy:
        # Quietest spectral power across phrases is a conservative stationary bleed floor.
        # Do not treat all post-note reverb as noise or subtract the entire tail.
        quiet = power[gate < 0.5]
        if len(quiet) >= 3:
            floor = np.minimum(np.quantile(quiet, 0.25, axis=0), np.quantile(power, 0.25, axis=0))
            residual = np.maximum(power - 1.5 * floor, 0)
            # Retain weak genuine components rather than making unsupported bins vanish.
            power = 0.05 * power + 0.95 * residual
    amplitude = np.sqrt(power.sum(axis=1))
    scale = max(
        float(np.quantile(amplitude[gate > 0.5], 0.90))
        if np.any(gate > 0.5)
        else float(amplitude.max()),
        1e-12,
    )
    return power, np.clip(amplitude / scale, 0, 1)


@lru_cache(maxsize=16)
def _dct(bands: int) -> Audio:
    return np.cos(np.pi / bands * (np.arange(bands) + 0.5) * np.arange(1, 13)[:, None])


def _embedding(power: Audio, amplitude: Audio, gate: Audio) -> Audio:
    """Fixed compact timbre embedding: pooled log spectrum, energy, and cepstral change."""
    bins = np.arange(0, power.shape[1], 4)
    broad = np.add.reduceat(power, bins, axis=1)
    pieces = []
    # Use three equal timeline regions; same MIDI across candidates is required.
    for section in np.array_split(np.arange(len(gate)), 3):
        if not len(section):
            section = np.asarray([len(gate) - 1], dtype=np.intp)
        p, w = broad[section], amplitude[section] * (0.25 + 0.75 * gate[section])
        avg = (p * w[:, None]).sum(axis=0)
        avg /= max(float(avg.sum()), 1e-20)
        log = np.log(np.maximum(avg, 1e-6))
        cepstrum = (_dct(len(avg)) @ log) / len(avg)
        pieces.extend(cepstrum.tolist())
        pieces.append(float(np.mean(amplitude[section])))
        pieces.append(float(np.std(amplitude[section])))
    return np.asarray(pieces)


def measure_stem(
    features: PhraseFeatures,
    rate: int,
    spans: NoteSpans,
    *,
    noisy: bool,
) -> StemProfile:
    powers, amplitudes, gates = [], [], []
    for (distribution, level), window in zip(features.spectrum, FFT_SIZES, strict=True):
        gate = _gate_weights(len(level), rate, window, spans)
        power, amplitude = _clean_spectrum(distribution, level, gate, noisy=noisy)
        powers.append(power)
        amplitudes.append(amplitude)
        gates.append(gate)
    return StemProfile(
        tuple(powers),
        tuple(amplitudes),
        tuple(gates),
        _embedding(powers[1], amplitudes[1], gates[1]),
    )


def masked_distance(reference: StemProfile, candidate: StemProfile) -> dict[str, float]:
    """Compare target-supported bands with bleed-robust, note-timed amplitude traces."""
    shapes, envelopes, coverages = [], [], []
    for target, actual, ta, aa, gate in zip(
        reference.spectral_power,
        candidate.spectral_power,
        reference.levels,
        candidate.levels,
        candidate.active,
        strict=True,
    ):
        expected = actual / np.maximum(actual.sum(axis=1, keepdims=True), 1e-20)
        observed = target / np.maximum(target.sum(axis=1, keepdims=True), 1e-20)
        # Soft support extends to nearby log-frequency bands to tolerate detune/blur.
        support = (
            expected
            + 0.5 * np.pad(expected[:, :-1], ((0, 0), (1, 0)))
            + 0.5 * np.pad(expected[:, 1:], ((0, 0), (0, 1)))
        )
        support = support / np.maximum(support.max(axis=1, keepdims=True), 1e-20)
        support = np.sqrt(support)
        target_masked = observed * support
        actual_masked = expected * support
        coverage = target_masked.sum(axis=1)
        target_masked /= np.maximum(coverage[:, None], 1e-20)
        actual_masked /= np.maximum(actual_masked.sum(axis=1, keepdims=True), 1e-20)
        shape = np.sqrt(((np.sqrt(target_masked) - np.sqrt(actual_masked)) ** 2).sum(axis=1) / 2)
        weight = aa * (0.2 + 0.8 * gate)
        total = max(float(weight.sum()), 1e-20)
        shapes.append(float(np.sum(weight * shape) / total))
        coverages.append(float(np.sum(weight * (1 - coverage)) / total))
        # The candidate support removes unrelated spectral energy before measuring envelope.
        masked_level = ta * np.sqrt(coverage)
        scale = max(
            float(np.quantile(masked_level[gate > 0.5], 0.90))
            if np.any(gate > 0.5)
            else float(masked_level.max()),
            1e-12,
        )
        masked_level = np.clip(masked_level / scale, 0, 1)
        # Include missed expected activity and quiet-frame contamination.
        envelope = np.abs(np.sqrt(masked_level) - np.sqrt(aa))
        envelopes.append(float(np.mean(envelope * (0.35 + 0.65 * gate))))
    return {
        "masked_spectral": float(np.mean(shapes)),
        "masked_envelope": float(np.mean(envelopes)),
        "missing_support": float(np.mean(coverages)),
        "embedding": float(np.sqrt(np.mean((reference.embedding - candidate.embedding) ** 2))),
    }


PAIR_COLUMNS = (
    "synth",
    "shared",
    "general",
    "routed",
    "routed_shared",
    "best_compatible",
    "masked_spectral",
    "masked_envelope",
    "missing_support",
    "embedding",
    "general_masked",
    "route_level_penalty",
)
ROUTES = ("synth", "general", *ROUTE_STEMS)


@dataclass(frozen=True)
class StemReferences:
    singles: dict[str, PhraseFeatures]
    routed: dict[str, PhraseFeatures]
    profiles: dict[str, StemProfile]


def measure_references(
    stems: Mapping[str, Audio],
    rate: int,
    spans: NoteSpans,
) -> StemReferences:
    """Measure compatible sums and individual model outputs on a common timeline."""
    singles = {name: measure(audio, rate, spans) for name, audio in stems.items()}
    routed = {name: measure(route_audio(stems, name), rate, spans) for name in ROUTES}
    profiles = {
        name: measure_stem(value, rate, spans, noisy=True) for name, value in routed.items()
    }
    return StemReferences(singles, routed, profiles)


def base_distance(reference: PhraseFeatures, candidate: PhraseFeatures) -> float:
    return float(distance(reference, candidate)["score"]) if reference.status == "ok" else 1.0


def shared_distance(reference: PhraseFeatures, candidate: PhraseFeatures) -> float:
    if reference.status != "ok":
        return 1.0
    return 0.5 * (
        base_distance(reference, candidate) + shared_activity_distance(reference, candidate)
    )


def paired_components(
    references: StemReferences,
    candidate: PhraseFeatures,
    profile: StemProfile,
    label: str,
) -> Audio:
    """Return the exact feature column order shared by evaluation and ranking."""
    route = label if label in ROUTES else "synth"
    ref = references.routed[route]
    masked = masked_distance(references.profiles[route], profile)
    general_mask = masked_distance(references.profiles["general"], profile)
    max_rms = max(value.rms for value in references.singles.values())

    def penalty(value: PhraseFeatures) -> float:
        return float(
            min(0.3, 0.06 * max(0.0, -np.log10(max(value.rms, 1e-12) / max(max_rms, 1e-12))))
        )

    compatible = ROUTE_STEMS.get(route, ("synth",))
    best = min(
        base_distance(references.singles[name], candidate) + penalty(references.singles[name])
        for name in compatible
        if name in references.singles
    )
    return np.asarray(
        [
            base_distance(references.routed["synth"], candidate),
            shared_distance(references.routed["synth"], candidate),
            base_distance(references.routed["general"], candidate),
            base_distance(ref, candidate),
            shared_distance(ref, candidate),
            best,
            masked["masked_spectral"],
            masked["masked_envelope"],
            masked["missing_support"],
            masked["embedding"],
            0.5 * general_mask["masked_spectral"] + 0.5 * general_mask["masked_envelope"],
            penalty(ref),
        ]
    )
