"""Research-only effects-aware decoding using level-invariant signal evidence."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, replace

import numpy as np

from acoustic.features import RATE, Audio
from acoustic.note_model import BasicPitch, NoteSpan


def route_features(x: Audio) -> Audio:
    """Level-independent spectrum and amplitude distributions, not known rig labels."""
    if len(x) < 2048 or not np.any(x):
        return np.zeros(19)
    frames = np.lib.stride_tricks.sliding_window_view(x, 2048)[::1024]
    energy = np.mean(frames**2, axis=1)
    active = energy >= np.max(energy) * 0.001
    frames, energy = frames[active], energy[active]
    p = np.abs(np.fft.rfft(frames * np.hanning(2048), axis=1)) ** 2
    total = np.maximum(p.sum(axis=1), 1e-20)
    freq = np.fft.rfftfreq(2048, 1 / RATE)
    edges = (0, 120, 250, 500, 1000, 2000, 4000, 6500, 10000)
    values = []
    for low, high in itertools.pairwise(edges):
        relative = p[:, (freq >= low) & (freq < high)].sum(axis=1) / total
        values.extend(np.quantile(np.log10(np.maximum(relative, 1e-8)), [0.25, 0.75]))
    db = 10 * np.log10(np.maximum(energy, 1e-20))
    values.extend(np.quantile(db - np.quantile(db, 0.95), [0.1, 0.5]))
    crest = 20 * np.log10(np.max(np.abs(frames), axis=1) / np.sqrt(energy))
    values.append(float(np.median(crest)))
    return np.asarray(values)


@dataclass(frozen=True)
class Route:
    center: list[float]
    scale: list[float]
    weights: list[float]
    threshold: float

    def score(self, features: Audio) -> float:
        return float((features - self.center) / self.scale @ self.weights)

    def applies(self, features: Audio) -> bool:
        return self.score(features) > self.threshold


def fit_route(x: Audio, processed: Audio) -> Route:
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 0.1)
    features = (x - center) / scale
    targets = processed - processed.mean()
    # Balanced labels: five effected renditions per DI.
    weight = np.where(processed > 0, 1.0, 5.0)
    weights = np.linalg.solve(
        features.T @ (features * weight[:, None]) + 8 * np.eye(x.shape[1]),
        features.T @ (targets * weight),
    )
    scores = features @ weights
    # Conservative margin, selected without any user material.
    threshold = float(np.max(scores[processed == 0]) + 0.05)
    return Route(center.tolist(), scale.tolist(), weights.tolist(), threshold)


@dataclass(frozen=True)
class Decoder:
    frame: float
    attack: float
    minimum: int
    anchor: bool
    trim: float = 0.0
    echo: bool = False
    onset_led: bool = False


def candidate(
    activity: Audio, attacks: Audio, samples: int, sample_step: float, config: Decoder
) -> list[NoteSpan]:
    if config.onset_led:
        from acoustic.guitar_mix_decoder import decode_guitar_mix

        notes = decode_guitar_mix(activity, attacks, samples, sample_step / RATE)
    else:
        notes = BasicPitch._decode(
            activity, attacks, samples, sample_step, config.frame, config.attack, config.minimum
        )
    step = sample_step / RATE
    prior_end: dict[int, float] = {}
    prior_attack: dict[int, tuple[float, float]] = {}
    result = []
    for note in notes:
        k = note.pitch - 21
        frame = min(len(attacks) - 1, round(note.start / step))
        left, right = max(0, frame - 5), min(len(attacks), frame + 6)
        peak = left + int(np.argmax(attacks[left:right, k]))
        strength = float(attacks[peak, k])
        start = note.start
        if config.anchor and strength >= 0.3:
            start = max(prior_end.get(note.pitch, 0.0), peak * step)
            if start >= note.end - step:
                start = note.start
        # A weak repeated pitch in the echo interval is not a new played attack
        # unless its independent onset posterior supports that interpretation.
        previous = prior_attack.get(note.pitch)
        if config.echo and previous is not None:
            dt = start - previous[0]
            if 0.12 <= dt <= 0.65 and strength < min(0.45, previous[1] * 0.55):
                continue
        # Remove a bounded tail, without erasing short repeated attacks.
        end = max(start + min(0.05, note.end - start), note.end - config.trim)
        result.append(replace(note, start=start, end=end))
        prior_end[note.pitch] = end
        prior_attack[note.pitch] = (start, strength)
    return sorted(result, key=lambda n: n.start)


def baseline(
    model: BasicPitch, x: Audio, activity: Audio, attacks: Audio, sample_step: float
) -> list[NoteSpan]:
    """The current isolated guitar prediction path using cached original activations."""
    from acoustic.note_release import guitar_release_input, match_release_candidates

    notes = BasicPitch._decode(activity, attacks, len(x), sample_step, 0.47, 0.70, 7)
    cleaned = guitar_release_input(x) if notes else None
    if cleaned is None:
        return notes
    a, b, step = model._activations(cleaned)
    alternate = BasicPitch._decode(a, b, len(cleaned), step, 0.20, 0.70, 4)
    return match_release_candidates(notes, alternate, 1.0, len(x) / RATE)
