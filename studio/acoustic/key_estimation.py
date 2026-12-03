"""Tuning-aware pitch-class and chord evidence for major/minor key estimation."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from .clock_features import RATE, Audio
from .key_model import WEIGHTS

NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
KEYS = tuple(f"{note} {mode}" for mode in ("major", "minor") for note in NAMES)
FRAME = 8192
HOP = 2048
PROFILES = {
    "krumhansl": (
        (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88),
        (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17),
    ),
    "temperley": (
        (5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0),
        (5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0),
    ),
    "shaath": (
        (6.6, 2.0, 3.5, 2.3, 4.6, 4.0, 2.5, 5.2, 2.4, 3.7, 2.3, 3.4),
        (6.5, 2.7, 3.5, 5.4, 2.6, 3.5, 2.5, 5.2, 4.0, 2.7, 4.3, 3.2),
    ),
    "temperley2005": (
        (0.748, 0.060, 0.488, 0.082, 0.67, 0.46, 0.096, 0.715, 0.104, 0.366, 0.057, 0.4),
        (0.712, 0.084, 0.474, 0.618, 0.049, 0.46, 0.105, 0.747, 0.404, 0.067, 0.133, 0.33),
    ),
    "diatonic": (
        (1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0),
        (1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0),
    ),
}


@dataclass(frozen=True)
class KeyEvidence:
    chroma: Audio
    bass: Audio
    chords: Audio
    notes: Audio
    strength: float
    duration: float


@dataclass(frozen=True)
class KeyFrames:
    chroma: Audio
    bass: Audio
    tonalness: Audio
    times: Audio
    duration: float
    pitched_seconds: Audio


def _normalize(hist: Audio) -> Audio:
    return hist / max(float(hist.sum()), 1e-12)


def _norm_rows(matrix: Audio) -> Audio:
    return matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1e-12)


def key_frames(x: Audio) -> KeyFrames:
    """Collect narrow spectral peaks at the prepared audio clock, without assuming a tempo."""
    audio = np.pad(x, (FRAME // 2, FRAME // 2))
    frames = np.lib.stride_tricks.sliding_window_view(audio, FRAME)[::HOP]
    chroma = np.zeros((len(frames), 12))
    bass = np.zeros_like(chroma)
    tonalness = np.zeros(len(frames))
    observations: list[tuple[NDArray[np.int64], Audio, Audio, NDArray[np.bool_]]] = []
    pitched = np.zeros_like(chroma, dtype=bool)
    window = np.hanning(FRAME)
    low = round(55 * FRAME / RATE)
    high = round(5000 * FRAME / RATE)
    tuning = 0j
    for start in range(0, len(frames), 128):
        spectrum = np.abs(np.fft.rfft(frames[start : start + 128] * window))
        middle = spectrum[:, low:high]
        top = np.partition(middle, -12, axis=1)[:, -12:]
        concentration = np.sum(top**2, axis=1) / np.maximum(np.sum(middle**2, axis=1), 1e-12)
        tonalness[start : start + len(spectrum)] = concentration
        frame, index = np.where(
            (middle > spectrum[:, low - 1 : high - 1])
            & (middle >= spectrum[:, low + 1 : high + 1])
            & (middle > 0.055 * middle.max(axis=1, keepdims=True))
        )
        index += low
        if not len(index):
            continue
        center = spectrum[frame, index]
        logleft = np.log(np.maximum(spectrum[frame, index - 1], 1e-12))
        logright = np.log(np.maximum(spectrum[frame, index + 1], 1e-12))
        logcenter = np.log(np.maximum(center, 1e-12))
        delta = np.clip(
            0.5 * (logleft - logright) / np.minimum(logleft - 2 * logcenter + logright, -1e-12),
            -0.5,
            0.5,
        )
        pitch = 69 + 12 * np.log2((index + delta) * RATE / FRAME / 440)
        relative = np.sqrt(center / np.maximum(middle[frame].max(axis=1), 1e-12))
        # A sweeping drum transient can concentrate power in a few FFT bins without
        # a stable pitch. Require a narrow peak carrying a meaningful share of the
        # whole spectrum, including sub-bass power outside the chroma range.
        power = spectrum**2
        total = power[:, :high].sum(axis=1)
        narrow = power[frame, index - 1] + power[frame, index] + power[frame, index + 1]
        neighborhood = sum(power[frame, index + j] for j in range(-6, 7))
        supported = (narrow >= 0.005 * np.maximum(total[frame], 1e-12)) & (
            narrow >= 0.60 * neighborhood
        )
        observations.append((np.asarray(frame + start, dtype=np.int64), pitch, relative, supported))
        tune_weight = relative * (pitch >= 45) * (pitch < 91) * concentration[frame]
        tuning += complex(np.sum(tune_weight * np.exp(2j * np.pi * pitch)))
    offset = np.angle(tuning) / (2 * np.pi) if abs(tuning) > 0 else 0.0
    for frame, pitch, relative, supported in observations:
        tuned = pitch - offset
        nearest = np.rint(tuned)
        pc = nearest.astype(np.int64) % 12
        pitched[frame[supported], pc[supported]] = True
        weights = relative * np.cos(np.pi * (tuned - nearest)) ** 2
        np.add.at(chroma, (frame, pc), weights)
        # Emphasize low-register fundamentals without requiring a bass stem.
        bass_weights = weights * (pitch < 58) * np.clip((65 - pitch) / 20, 0, 1)
        np.add.at(bass, (frame, pc), bass_weights)
    chroma = _norm_rows(chroma)
    bass = _norm_rows(bass)
    weights = np.clip((tonalness - 0.06) / 0.25, 0, 1)
    # Suppress isolated transients and preserve sustained harmonic content.
    chroma = ndimage.median_filter(chroma, size=(3, 1), mode="nearest") * weights[:, None]
    bass = ndimage.median_filter(bass, size=(3, 1), mode="nearest") * weights[:, None]
    stable = ndimage.minimum_filter1d(pitched, size=3, axis=0, mode="constant")
    pitched_seconds = stable.sum(axis=0).astype(np.float64) * HOP / RATE
    return KeyFrames(
        chroma,
        bass,
        tonalness,
        np.arange(len(frames)) * HOP / RATE,
        len(x) / RATE,
        pitched_seconds,
    )


def collect_evidence(
    frames: KeyFrames,
    note_hist: Audio | None = None,
    start: float = 0.0,
    end: float | None = None,
) -> KeyEvidence:
    """Summarize spectral and chord evidence for an arbitrary source-time region."""
    right = frames.duration if end is None else end
    selected = (frames.times >= start) & (frames.times < right)
    if not selected.any():
        return KeyEvidence(np.zeros(12), np.zeros(12), np.zeros(24), np.zeros(12), 0, 0)
    chroma = frames.chroma[selected]
    bass = frames.bass[selected]
    templates = np.zeros((24, 12))
    for mode, third in enumerate((4, 3)):
        for root in range(12):
            templates[mode * 12 + root, [root, (root + third) % 12, (root + 7) % 12]] = 1
    normalized = _norm_rows(chroma)
    similarity = normalized @ templates.T + 0.25 * np.tile(_norm_rows(bass), (1, 2))
    best = similarity.argmax(axis=1)
    confidence = np.maximum(0, similarity.max(axis=1) - 0.5) * chroma.sum(axis=1)
    chords = np.bincount(best, weights=confidence, minlength=24).astype(np.float64)
    histogram = _normalize(chroma.sum(axis=0))
    bass_hist = _normalize(bass.sum(axis=0))
    notes = np.zeros(12) if note_hist is None else _normalize(note_hist)
    strength = float(np.median(frames.tonalness[selected]))
    return KeyEvidence(histogram, bass_hist, _normalize(chords), notes, strength, right - start)


def _standardize(v: Audio) -> Audio:
    centered = v - v.mean()
    return centered / max(float(np.linalg.norm(centered)), 1e-12)


def profile_scores(hist: Audio, name: str) -> Audio:
    major, minor = PROFILES[name]
    profiles = np.array([np.roll(p, i) for p in (major, minor) for i in range(12)])
    profiles = np.stack([_standardize(p) for p in profiles])
    return profiles @ _standardize(hist)


def key_scores(
    evidence: KeyEvidence,
    profile: str = "krumhansl",
    bass_weight: float = 0.0,
    chord_weight: float = 0.0,
    note_weight: float = 0.0,
) -> Audio:
    """Combine independent pitch-class, bass and chord-root votes on a common 24-key axis."""
    score = profile_scores(evidence.chroma, profile)
    if bass_weight:
        score += bass_weight * profile_scores(evidence.bass, profile)
    if chord_weight:
        chord = evidence.chords.reshape(2, 12)
        roots = chord.sum(axis=0)
        chord_score = np.tile(roots, 2) + evidence.chords
        score += chord_weight * (_standardize(chord_score) * 2)
    if note_weight:
        score += note_weight * profile_scores(evidence.notes, profile)
    return score


def likely_key(scores: Audio, evidence: KeyEvidence, margin: float = 0.03) -> str | None:
    """Abstain on percussion, silence, or ambiguous tonal evidence."""
    if evidence.duration < 2 or evidence.strength < 0.10 or np.count_nonzero(evidence.chroma) < 5:
        return None
    top = np.argsort(scores)[-2:]
    if scores[top[-1]] - scores[top[-2]] < margin:
        return None
    return KEYS[int(top[-1])]


def rotated_features(evidence: KeyEvidence) -> Audio:
    """Build a mode-specific feature row at each possible tonic."""
    feature = np.r_[evidence.chroma, evidence.bass, evidence.chords].reshape(4, 12)
    result = np.zeros((24, 98))
    for candidate in range(24):
        tonic = candidate % 12
        mode = candidate // 12
        block = np.r_[1.0, np.roll(feature, -tonic, axis=1).ravel() * 4]
        result[candidate, mode * 49 : (mode + 1) * 49] = block
    return result


def estimate_key(x: Audio) -> str | None:
    """Return the frozen spectral key candidate; never depend on an estimated beat grid."""
    frames = key_frames(x)
    # Key signatures need evidence beyond one resonating drum or a narrowband noise peak.
    minimum_support = max(0.30, 0.015 * frames.duration)
    if np.count_nonzero(frames.pitched_seconds >= minimum_support) < 3:
        return None
    evidence = collect_evidence(frames)
    scores = rotated_features(evidence) @ np.asarray(WEIGHTS)
    return likely_key(scores, evidence, margin=0.0)
