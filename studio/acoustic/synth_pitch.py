"""Evidence-based synth pitch hypothesis selection after release refinement.

The selector compares the original note with octave and adjacent-semitone
alternatives. MIDI key register is not uniquely identifiable from every patch;
the output remains machine candidates, not the source synthesizer's key presses.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .features import RATE, Audio

if TYPE_CHECKING:
    from .note_model import NoteSpan

HOP = 256
SHIFTS = (0, 12, -12, 1, -1)
# Calibrated using only the frozen tuning partition. See research/synth_pitch.py.
WEIGHTS = np.array(
    [
        -4.709216046010562,
        0.6740208535181685,
        0.47812563846873235,
        0.2959882170067967,
        -1.448641140962509,
        0.0,
        0.0,
        0.5686055969352567,
        0.4041139943680598,
        -0.6291216207154753,
        -1.0204960619722274,
        0.9261457390069386,
        -0.6949618408929016,
        0.11710267213737977,
        0.3273188429928837,
        -0.40153470281587245,
        0.24563715202445965,
        0.23049791648426532,
        0.4132019484241025,
        0.6196901322327932,
        0.019224551047165153,
        0.20500543194034904,
        0.2561061602439559,
        0.5406226108535614,
        0.06021527122995817,
        0.20754677586261483,
        -0.004978786445147218,
        0.11238810631332917,
        0.6642533256981414,
        0.06768607196443592,
    ],
    dtype=np.float64,
)
MIN_LOGIT = -2.5
MERGE_SECONDS = 0.075


def harmonic_bands(
    x: Audio,
    *,
    window: int = 4096,
    hop: int = HOP,
    fft_size: int = 16384,
    partials: int = 6,
    width: float = 0.023,
) -> tuple[Audio, Audio, Audio, Audio]:
    """Detune-tolerant, multi-partial magnitude, computed in bounded FFT batches.

    Odd partials add lower-octave evidence not shared by the upper octave's harmonics.
    Weighted harmonic evidence is complementary to the network note score.
    """
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(x, (window // 2, window // 2)), window
    )[::hop]
    hz = 440 * 2.0 ** ((np.arange(21, 109) - 69) / 12)
    hz = hz[:, None] * np.arange(1, partials + 1)
    frequency = np.arange(fft_size // 2 + 1) * RATE / fft_size
    bins = [
        np.flatnonzero(np.abs(frequency - f) <= max(RATE / fft_size, f * width)) for f in hz.ravel()
    ]
    fundamental = np.zeros((len(frames), 88))
    odd = np.zeros_like(fundamental)
    harmonic = np.zeros_like(fundamental)
    peak = np.zeros(len(frames))
    taper = np.hanning(window)
    for start in range(0, len(frames), 64):
        mag = np.abs(np.fft.rfft(frames[start : start + 64] * taper, fft_size))
        end = start + len(mag)
        peak[start:end] = mag.max(axis=1)
        values = np.stack(
            [mag[:, b].max(axis=1) if len(b) else np.zeros(len(mag)) for b in bins], axis=1
        ).reshape(-1, 88, partials)
        fundamental[start:end] = values[:, :, 0]
        harmonic[start:end] = np.sqrt(np.sum(values**2 / np.arange(1, partials + 1), axis=2))
        if partials >= 5:
            odd[start:end] = np.sqrt(
                values[:, :, 0] ** 2 + 0.5 * values[:, :, 2] ** 2 + 0.33 * values[:, :, 4] ** 2
            )
    return fundamental, odd, harmonic, peak


def spectral_features(x: Audio, notes: list[NoteSpan]) -> list[dict[str, float]]:
    """Summarize pitch and local attack energy at the start of each admitted span."""
    fundamental, odd, harmonic, peak = harmonic_bands(x)
    step = HOP / RATE
    result: list[dict[str, float]] = []
    for note in notes:
        at, end = round(note.start / step), round(note.end / step)
        p = note.pitch - 21
        begin = min(len(peak) - 1, max(0, at + 2))
        finish = min(len(peak), max(begin + 1, min(end, at + 18)))
        local = slice(begin, finish)
        scale = max(1e-12, float(np.median(peak[local])))
        f0 = np.median(fundamental[local], axis=0)
        h = np.median(harmonic[local], axis=0)
        o = np.median(odd[local], axis=0)
        before = fundamental[max(0, at - 10) : max(1, at - 3), p]
        after = fundamental[local, p]
        old = float(np.mean(fundamental[max(0, at - 20) : max(1, at - 4), p]))
        row = {
            "amp": float(f0[p] / scale),
            "harm": float(h[p] / scale),
            "odd": float(o[p] / scale),
            "rise": float((np.mean(after) + 1e-6) / (np.mean(before) + 1e-6)),
            "level": float(np.median(peak[local]) / max(1e-12, float(np.max(peak)))),
            "novelty": float((np.mean(after) - old) / scale),
        }
        for k in (-24, -19, -12, -7, -1, 1, 7, 12, 19, 24):
            if 0 <= p + k < 88:
                row[f"amp{k}"] = float(f0[p + k] / scale)
                row[f"odd{k}"] = float(o[p + k] / scale)
        result.append(row)
    return result


def hypothesis_features(
    notes: list[NoteSpan],
    spectral: list[dict[str, float]],
    shifts: tuple[int, ...] = SHIFTS,
) -> Audio:
    """Represent each hypothesis with waveform, network and layer/register evidence."""
    if not notes:
        return np.zeros((0, len(shifts), 30))
    pitches = np.array([n.pitch for n in notes])
    starts = np.array([n.start for n in notes])
    ends = np.array([n.end for n in notes])
    scores = np.array([n.score for n in notes])
    durations = ends - starts
    # Patch-relative register is estimated from stronger network candidates.
    center = float(np.median(pitches))
    stronger = float(np.median(pitches[scores >= np.quantile(scores, 0.60)]))
    rows = []
    for i, (note, f) in enumerate(zip(notes, spectral, strict=True)):
        others = np.arange(len(notes)) != i
        distance = np.abs(starts - note.start)
        overlap = np.maximum(0, np.minimum(ends, note.end) - np.maximum(starts, note.start))
        overlap /= np.maximum(0.1, np.minimum(durations, note.end - note.start))
        near = (distance <= 0.1) & others
        row = []
        for shift in shifts:
            p = note.pitch + shift
            same = (pitches == p) & (distance <= 0.22) & others
            octave = (np.abs(pitches - p) % 12 == 0) & (distance <= 0.15) & others
            amp = f["amp"] if not shift else f.get(f"amp{shift}", 0)
            odd = f["odd"] if not shift else f.get(f"odd{shift}", 0)
            peer = scores[same].max() if same.any() else 0
            sibling = scores[octave].max() if octave.any() else 0
            # Column order is shared with the training recipe. The octave and
            # semitone flags permit different priors for competing explanations.
            row.append(
                [
                    1,
                    shift == 0,
                    shift == 12,
                    shift == -12,
                    abs(shift) == 1,
                    abs(shift) == 19,
                    abs(shift) == 7,
                    note.score,
                    np.log1p(note.end - note.start),
                    (p - 65) / 12,
                    abs(p - 65) / 12,
                    abs(p - stronger) / 12,
                    abs(p - center) / 12,
                    np.log1p(5 * amp),
                    np.log1p(5 * odd),
                    np.log1p(5 * f["amp"]),
                    np.log1p(5 * f["odd"]),
                    np.log1p(5 * f["harm"]),
                    np.clip(np.log(max(0.01, f["rise"])), -4, 4),
                    f["level"],
                    f["novelty"],
                    peer,
                    sibling,
                    (overlap[same].max() if same.any() else 0),
                    np.log1p(near.sum()),
                    np.log1p(octave.sum()),
                    (stronger - 65) / 12,
                    (center - 65) / 12,
                    note.score * int(shift == 0),
                    amp / max(0.05, f["amp"]),
                ]
            )
        rows.append(row)
    return np.asarray(rows, dtype=np.float64)


def select_hypotheses(
    notes: list[NoteSpan],
    features: Audio,
    weights: Audio = WEIGHTS,
    *,
    shifts: tuple[int, ...] = SHIFTS,
    threshold: float = MIN_LOGIT,
    original_bias: float = 0.0,
    drop: bool = True,
    merge_seconds: float = MERGE_SECONDS,
) -> list[NoteSpan]:
    """Choose at most one hypothesis per original span; retain its absolute release."""
    if not notes:
        return []
    logits = features @ weights
    logits[:, 0] += original_bias
    ranked: list[tuple[float, NoteSpan]] = []
    for i, note in enumerate(notes):
        row = logits[i]
        for j, shift in enumerate(shifts):
            if not 21 <= note.pitch + shift <= 108:
                row[j] = -np.inf
        j = int(np.argmax(row))
        if row[j] < threshold:
            if drop:
                continue
            j = 0
        ranked.append((float(row[j]), replace(note, pitch=note.pitch + shifts[j])))
    # A harmonic layer may give multiple events for the same key. Keep the
    # strongest explanation before enforcing the next same-key attack boundary.
    selected: list[NoteSpan] = []
    for _, note in sorted(ranked, key=lambda pair: -pair[0]):
        if merge_seconds and any(
            n.pitch == note.pitch and abs(n.start - note.start) <= merge_seconds for n in selected
        ):
            continue
        selected.append(note)
    following: dict[int, float] = {}
    out: list[NoteSpan] = []
    for note in sorted(selected, key=lambda n: -n.start):
        end = min(note.end, following.get(note.pitch, note.end))
        if end > note.start:
            out.append(replace(note, end=end))
            following[note.pitch] = note.start
    return out[::-1]


def correct_onsets(x: Audio, notes: list[NoteSpan]) -> list[NoteSpan]:
    """Track the pitch-specific rising envelope back through a slow attack.

    This does not split sliding pitch into new notes. It permits only an earlier
    onset, within approximately 200 ms, and leaves the estimated absolute release untouched.
    """
    hop = 128
    _, _, harmonic, _ = harmonic_bands(
        x, window=2048, hop=hop, fft_size=8192, partials=4, width=0.024
    )
    step = hop / RATE
    smoothed = gaussian_filter1d(harmonic, 1.5, axis=0)
    result = []
    for note in notes:
        pitch_energy = smoothed[:, note.pitch - 21]
        at = min(len(pitch_energy) - 1, round(note.start / step))
        end = round(note.end / step)
        begin = max(0, at - round(0.2 / step))
        stop = min(len(pitch_energy), at + round(0.12 / step) + 1)
        peak = max(
            1e-9,
            float(
                np.max(
                    pitch_energy[
                        at : min(len(pitch_energy), max(at + 1, min(end, at + round(0.16 / step))))
                    ]
                )
            ),
        )
        below = np.flatnonzero(pitch_energy[begin:stop] < peak * 0.2)
        earlier = below[below + begin < at + round(0.035 / step)]
        pos = begin + earlier[-1] + 1 if len(earlier) else at
        start = min(note.start, float(pos) * step)
        result.append(replace(note, start=start) if start < note.end - 0.04 else note)
    return result


def refine_synth_pitches(x: Audio, notes: list[NoteSpan]) -> list[NoteSpan]:
    if not notes or not np.any(x):
        return notes
    spectral = spectral_features(x, notes)
    corrected = correct_onsets(x, notes)
    return select_hypotheses(corrected, hypothesis_features(corrected, spectral))
