"""Measured effect cues and local approximations for the optional rehearsal audition."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite

import numpy as np
from numpy.typing import NDArray

from arrangement.domain import Record

MEASUREMENTS = (
    ("delay_candidate_ms", "delay", "ms"),
    ("amplitude_modulation_hz", "modulation", "Hz"),
    ("decay_20db_seconds", "reverb", "s decay"),
)


@dataclass(frozen=True)
class EffectCue:
    player: str
    bar: int
    effect: str
    value: float
    unit: str
    device: str | None


def measured_cues(decisions: list[Record]) -> list[EffectCue]:
    result = []
    for row in decisions:
        if (row.get("shared_cover") and not row.get("cover_performance")) or (
            row.get("shared_layers") and not row.get("layer_performance")
        ):
            # A borrowed voice or keyboard layer shares the primary player's tone. Independent
            # source effects would modify the core part too, so do not audition these.
            continue
        evidence = row.get("effects")
        if row["status"] != "assigned" or not isinstance(evidence, dict):
            continue
        for key, effect, unit in MEASUREMENTS:
            value = evidence.get(key)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or value <= 0
            ):
                continue
            device = None
            if effect in row.get("available_effects", []):
                device = row.get("processor") or row["instrument"]
            result.append(EffectCue(row["player"], row["bar"], effect, value, unit, device))
    return result


def effect_difference(
    signal: NDArray[np.float32], cue: EffectCue, rate: int
) -> NDArray[np.float32]:
    """Return a bounded wet-minus-dry signal that starts and stops inside this cue."""
    size = len(signal)
    result = np.zeros(size, dtype=np.float32)
    if cue.effect == "modulation":
        phase = np.arange(size) * (2 * np.pi * cue.value / rate)
        result[:] = -0.24 * (0.5 - 0.5 * np.cos(phase)) * signal
    elif cue.effect == "delay":
        delay = max(1, round(cue.value * rate / 1000))
        for repeat, level in ((1, 0.25), (2, 0.10), (3, 0.04)):
            offset = delay * repeat
            if offset < size:
                result[offset:] += level * signal[:-offset]
    else:
        # Nonuniform reflections decay 20 dB in the measured interval.
        delays = np.geomspace(0.014, min(3.0, max(0.035, cue.value * 2)), 29)
        weights = 10 ** (-delays / cue.value)
        weights *= 0.34 / max(1.0, float(weights.sum()))
        for seconds, weight in zip(delays, weights):
            offset = max(1, round(float(seconds) * rate))
            if offset < size:
                result[offset:] += weight * signal[:-offset]
    fade = min(size // 2, round(0.008 * rate))
    if fade > 0:
        ramp = np.linspace(0, 1, fade, dtype=np.float32)
        result[:fade] *= ramp
        result[-fade:] *= ramp[::-1]
    return result


def add_player_effects(
    stem: NDArray[np.float32],
    delta: NDArray[np.float32],
    cues: list[EffectCue],
    bar_boundaries: list[int],
    rate: int,
) -> None:
    grouped: dict[tuple[str, float, str], list[EffectCue]] = defaultdict(list)
    for cue in cues:
        if cue.device is not None:
            grouped[cue.effect, cue.value, cue.device].append(cue)
    for group in grouped.values():
        first = last = group[0]
        for next_cue in [*group[1:], None]:
            if next_cue is not None and next_cue.bar == last.bar + 1:
                last = next_cue
                continue
            start, stop = bar_boundaries[first.bar - 1], bar_boundaries[last.bar]
            delta[start:stop] += effect_difference(stem[start:stop], first, rate)
            if next_cue is not None:
                first = last = next_cue
