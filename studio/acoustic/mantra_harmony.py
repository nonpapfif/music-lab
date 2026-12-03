"""Opt-in Mantra harmony candidates from separate lead and backing vocal stems.

The decoder is the frozen A1-default route from the vocal-harmony research benchmark:
a monophonic DSP lead track, Basic Pitch backing notes after coherent lead-leakage
subtraction, and local fractional pitch refinement. A candidate is emitted only when its
confidence reaches the frozen threshold; otherwise the report abstains.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import median_filter

from .features import RATE, Audio
from .note_model import BasicPitch, NoteSpan

SCHEMA = 1
HOP = 220
DT = HOP / RATE
WINDOW = 2048
FFT = 8192
PITCHES = np.arange(36.0, 88.01, 0.2)
FREQUENCIES = 440 * 2 ** ((PITCHES - 69) / 12)
HARMONICS = np.arange(1, 9)
BINS = np.rint(FREQUENCIES[:, None] * HARMONICS * FFT / RATE).astype(int)
SCALES = {"major": (0, 2, 4, 5, 7, 9, 11), "minor": (0, 2, 3, 5, 7, 8, 10)}
# Frozen A1-default backing decoder settings and Mantra fit threshold.
FRAME = 0.29
ONSET = 0.52
MINIMUM_FRAMES = 7
MINIMUM_FIT = 0.35


@dataclass(frozen=True)
class Note:
    start: float
    end: float
    pitch: float
    score: float = 1.0


def spectrum(x: Audio) -> Audio:
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, WINDOW // 2), WINDOW)[::HOP]
    return np.asarray(abs(np.fft.rfft(frames * np.hanning(WINDOW), FFT)), dtype=np.float32)


def salience(power: Audio) -> Audio:
    # Fundamental evidence is mandatory; harmonic support helps with weak fundamentals.
    v = power[:, BINS]
    total = (v / np.sqrt(HARMONICS)).sum(axis=-1)
    return total * np.minimum(1.0, v[:, :, 0] / np.maximum(total * 0.11, 1e-8))


def predominant_pitch(power: Audio) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    strengths = salience(power)
    best = strengths.max(axis=1)
    noise = np.median(power[:, 20:1000], axis=1)
    p = strengths.argmax(axis=1)
    value = strengths[np.arange(len(power)), p]
    valid = (value > 12 * noise) & (value > max(1e-4, float(np.max(best)) * 0.015))
    pitches = np.full(len(power), np.nan)
    scores = np.zeros(len(power))
    pitches[valid] = PITCHES[p[valid]]
    scores[valid] = value[valid] / np.maximum(best[valid], 1e-9)
    return pitches, scores


def track_notes(tracks: Audio, scores: Audio, minimum: int = 9, gap: int = 3) -> list[Note]:
    notes = []
    for m in range(36, 89):
        mask = abs(tracks - m) < 0.5
        active = mask.any(axis=1)
        # Fill brief inactive gaps, then remove fragments shorter than the minimum.
        cuts = np.flatnonzero(np.diff(np.r_[True, active, True])).reshape(-1, 2)
        for a, b in cuts:
            if a > 0 and b < len(active) and b - a <= gap:
                active[a:b] = True
        edges = np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2)
        for a, b in edges:
            if b - a < minimum:
                continue
            values = tracks[a:b][mask[a:b]]
            if not len(values):
                continue
            notes.append(
                Note(
                    a * DT, b * DT, float(np.median(values)), float(np.mean(scores[a:b][mask[a:b]]))
                )
            )
    return sorted(notes, key=lambda n: n.start)


def lead_notes(lead: Audio) -> list[Note]:
    pitch, scores = predominant_pitch(spectrum(lead))
    voiced = np.isfinite(pitch)
    if voiced.any():
        interpolated = np.interp(np.arange(len(pitch)), np.flatnonzero(voiced), pitch[voiced])
        pitch[voiced] = median_filter(interpolated, size=5)[voiced]
    return track_notes(pitch[:, None], scores[:, None], 8)


def subtract_leakage(back: Audio, lead: Audio) -> Audio:
    # Only remove waveform-coherent leakage, not a different singer at unison.
    n = min(len(back), len(lead))
    out = back.copy()
    for a in range(0, n, RATE // 2):
        b = min(n, a + RATE // 2)
        x, y = lead[a:b], back[a:b]
        power = float(x @ x)
        if power <= 1e-9:
            continue
        coefficient = float(x @ y) / power
        if abs(float(x @ y)) / max(float(np.linalg.norm(x) * np.linalg.norm(y)), 1e-9) > 0.25:
            out[a:b] -= coefficient * x
    return out


def refine(notes: list[NoteSpan], strengths: Audio, duration: float) -> list[Note]:
    result = []
    for n in notes:
        a, b = max(0, round(n.start / DT)), min(len(strengths), round(n.end / DT))
        bins = np.flatnonzero(abs(PITCHES - n.pitch) <= 0.61)
        if b > a and len(bins):
            best = bins[strengths[a:b, bins].argmax(axis=1)]
            pitch = float(np.median(PITCHES[best]))
        else:
            pitch = float(n.pitch)
        result.append(Note(max(0.0, n.start), min(duration, n.end), pitch, n.score))
    return result


def backing_notes(model: BasicPitch, lead: Audio, backing: Audio) -> list[Note]:
    clean = subtract_leakage(backing, lead)
    activity, attacks, step = model._activations(clean)
    spans = BasicPitch._decode(
        activity, attacks, len(clean), step, FRAME, ONSET, MINIMUM_FRAMES
    )
    return refine(spans, salience(spectrum(clean)), len(backing) / RATE)


def diatonic_shift(lead: int, step: int, key: dict[str, Any]) -> int:
    scale = SCALES[key["mode"]]
    root = key["root"]
    octave, pc = divmod(lead - root, 12)
    index = min(range(7), key=lambda j: abs(scale[j] - pc))
    q, r = divmod(octave * 7 + index + step, 7)
    return root + q * 12 + scale[r] - lead


def harmony_candidate(
    lead: list[Note], backing: list[Note], key: dict[str, Any], minimum_fit: float = MINIMUM_FIT
) -> dict[str, Any]:
    """Return the research Mantra candidate plus its confidence evidence."""
    # Match frame-paired pitch tracks; each possible shift gets its own support.
    frames = int(max([n.end for n in lead + backing], default=0.0) / DT) + 1
    lp = np.full(frames, np.nan)
    for n in sorted(lead, key=lambda n: n.score):
        lp[round(n.start / DT) : round(n.end / DT)] = round(n.pitch)
    active = np.zeros((frames, 128), bool)
    for n in backing:
        p = round(n.pitch)
        if 0 <= p < 128:
            active[round(n.start / DT) : round(n.end / DT), p] = True
    voiced = np.flatnonzero(np.isfinite(lp) & active.any(axis=1))
    evidence = {"paired_frames": int(len(voiced)), "lead_frames": int(np.isfinite(lp).sum())}
    if not len(voiced):
        return {"mode": "chromatic", "key": key, "voices": [], "evidence": evidence}
    base = lp[voiced].astype(int)
    results = {}
    for mode, limit in (("chromatic", 24), ("diatonic", 14)):
        choices = []
        for shift in range(-limit, limit + 1):
            if shift == 0:
                continue
            if mode == "chromatic":
                target = base + shift
            else:
                lookup = np.array([p + diatonic_shift(p, shift, key) for p in range(128)])
                target = lookup[base]
            support = (target >= 0) & (target < 128)
            hits = support & active[voiced, np.clip(target, 0, 127)]
            choices.append((float(hits.mean()), shift, hits, target))
        choices.sort(key=lambda v: v[0], reverse=True)
        selected: list[dict[str, Any]] = []
        explained = np.zeros_like(active[voiced])
        rejected = 0.0
        for fit, shift, hits, target in choices:
            new = hits & ~explained[np.arange(len(voiced)), np.clip(target, 0, 127)]
            if fit < minimum_fit or new.mean() < minimum_fit * 0.8:
                if len(selected) < 4:
                    rejected = max(rejected, float(new.mean()))
                continue
            explained[np.arange(len(voiced))[new], target[new]] = True
            selected.append({"shift": shift, "fit": fit})
            if len(selected) == 4:
                break
        coverage = float(explained.sum() / max(1, int(active[voiced].sum())))
        # Prefer the simpler chromatic hypothesis on ties.
        results[mode] = (coverage - 0.035 * len(selected), selected, coverage, rejected)
    mode = max(results, key=lambda m: results[m][0] + (0.01 if m == "chromatic" else 0.0))
    other = "diatonic" if mode == "chromatic" else "chromatic"
    _, voices, coverage, rejected = results[mode]
    evidence.update(
        coverage=coverage,
        mode_margin=float(results[mode][0] - results[other][0]),
        best_rejected=rejected,
        minimum_fit=min((v["fit"] for v in voices), default=0.0),
    )
    return {"mode": mode, "key": key, "voices": voices, "evidence": evidence}


# Frozen on tuning singers only (leave-one-singer-out target precision 0.80); see
# studio/research/vocal-harmony-2.md for the selection record.
CONFIDENCE_THRESHOLD = 0.2422271596885319


def confidence(candidate: dict[str, Any]) -> float:
    """Chromatic/diatonic mode margin times the weakest selected voice fit."""
    if not candidate["voices"]:
        return 0.0
    evidence = candidate["evidence"]
    return max(0.0, float(evidence["mode_margin"])) * float(evidence["minimum_fit"])
