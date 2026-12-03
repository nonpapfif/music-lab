"""A conservative event-level combiner for independent synth pitch evidence."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from .features import RATE, Audio
from .synth_pitch import correct_onsets, hypothesis_features, spectral_features

if TYPE_CHECKING:
    from .note_model import NoteSpan

SHIFTS = (0, 12, -12, 1, -1, 7, -7, 19, -19, 24, -24)
VARIANTS = 3


@dataclass(frozen=True)
class Hypotheses:
    notes: list[NoteSpan]
    starts: Audio
    features: Audio
    valid: np.ndarray


def _clip_features(
    notes: list[NoteSpan], spectral: list[dict[str, float]], seconds: float
) -> Audio:
    pitches = np.array([n.pitch for n in notes])
    starts = np.array([n.start for n in notes])
    ends = np.array([n.end for n in notes])
    # Bound the pairwise working set for long stems without changing the statistics.
    simultaneous = octave_pairs = active = 0
    for left in range(0, len(notes), 128):
        block = slice(left, left + 128)
        pair = np.abs(starts[block, None] - starts) < 0.07
        different = pitches[block, None] != pitches
        octave = (np.abs(pitches[block, None] - pitches) % 12 == 0) & different
        simultaneous += int(np.any(pair & different, axis=1).sum())
        octave_pairs += int(np.any(pair & octave, axis=1).sum())
        active += int(
            np.any(
                (starts[block, None] >= starts) & (starts[block, None] < ends) & different, axis=1
            ).sum()
        )
    return np.array(
        [
            np.log1p(len(notes) / max(0.1, seconds)),
            np.median(ends - starts),
            np.median([n.score for n in notes]),
            np.std(pitches) / 12,
            np.median([r["amp"] for r in spectral]),
            np.median([r["odd"] for r in spectral]),
            np.median([r["harm"] for r in spectral]),
            simultaneous / len(notes),
            octave_pairs / len(notes),
            active / len(notes),
        ]
    )


def hypotheses(
    x: Audio,
    notes: list[NoteSpan],
    activity: Audio,
    attacks: Audio,
    step: float,
    *,
    spectral: list[dict[str, float]] | None = None,
    corrected: list[NoteSpan] | None = None,
) -> Hypotheses:
    """Use waveform and neural timing/pitch features, never patch or ground-truth labels."""
    if not notes:
        return Hypotheses(notes, np.zeros((0, 0)), np.zeros((0, 0, 0)), np.zeros((0, 0), bool))
    spec = spectral if spectral is not None else spectral_features(x, notes)
    if corrected is None:
        corrected = correct_onsets(x, notes)
    original = hypothesis_features(notes, spec, SHIFTS)
    summary = _clip_features(notes, spec, len(x) / RATE)
    starts = np.zeros((len(notes), len(SHIFTS) * VARIANTS))
    valid = np.zeros(starts.shape, bool)
    rows = []
    for i, n in enumerate(notes):
        row = []
        for j, shift in enumerate(SHIFTS):
            pitch = n.pitch + shift
            p = pitch - 21
            frame = min(len(activity) - 1, round(n.start / step))
            lo = max(0, frame - round(0.19 / step))
            hi = min(len(activity), frame + round(0.13 / step) + 1)
            p = min(87, max(0, p))
            peak = lo + int(np.argmax(attacks[lo:hi, p]))
            for k, start in enumerate((n.start, corrected[i].start, peak * step)):
                a = min(len(activity) - 1, max(0, round(start / step)))
                b = max(a + 1, min(len(activity), round(n.end / step)))
                attack = attacks[max(0, a - 2) : min(len(activity), a + 3), p]
                frame_now = activity[a : min(b, a + 12), p]
                frame_all = activity[a:b, p]
                pre = activity[max(0, a - 8) : max(1, a - 2), p]
                base = activity[a : min(b, a + 12), n.pitch - 21]
                neural = [
                    float(attacks[a, p]),
                    float(np.max(attack)),
                    float(np.mean(frame_now)),
                    float(np.mean(frame_all)),
                    float(np.max(frame_all)),
                    float(np.mean(pre)),
                    float(np.mean(base)),
                    float(np.max(attacks[lo:hi, p])),
                    float(np.mean(frame_now) - np.mean(pre)),
                    (start - n.start) / 0.1,
                    abs(start - n.start) / 0.1,
                    k == 0,
                    k == 1,
                    k == 2,
                    shift / 12,
                    abs(shift) / 12,
                ]
                f = original[i, j]
                # Source-level context can distinguish dense upper harmonic layers from
                # sparse, confident monophonic performances without an instrument ID.
                interaction = summary[[0, 3, 4, 7, 8]] * float(shift != 0)
                row.append(
                    np.r_[
                        f, neural, summary, interaction, f[[7, 13, 14, 18, 20]] * float(shift == 0)
                    ]
                )
                col = j * VARIANTS + k
                starts[i, col] = start
                valid[i, col] = 21 <= pitch <= 108 and start < n.end - 0.035
        rows.append(row)
    return Hypotheses(notes, starts, np.asarray(rows), valid)


def decode(
    batch: Hypotheses,
    logits: Audio,
    *,
    threshold: float,
    shift_bias: float,
    onset_bias: float,
    allowed: str = "all",
    merge: float = 0.055,
) -> list[NoteSpan]:
    """Prefer existing notes unless a different hypothesis earns the calibrated margin."""
    if not batch.notes:
        return []
    scores = np.where(batch.valid, logits, -np.inf)
    scores[:, VARIANTS:] -= shift_bias
    scores[:, 0::VARIANTS] += onset_bias
    if allowed == "pitch":
        scores[:, 1::VARIANTS] = -np.inf
        scores[:, 2::VARIANTS] = -np.inf
    elif allowed == "timing":
        scores[:, VARIANTS:] = -np.inf
    elif allowed in ("supported", "strict"):
        f = batch.features
        # Columns 13/14 are the shifted fundamental/odd partial amplitudes;
        # 15/16 are their original-pitch counterparts. Neural local activity
        # columns 32/36 compare the target pitch with the admitted pitch.
        waveform = (f[:, :, 13] >= f[:, :, 15]) & (f[:, :, 14] >= f[:, :, 16])
        neural = (f[:, :, 32] >= f[:, :, 36]) & (f[:, :, 32] >= 0.3)
        supported = waveform | neural if allowed == "supported" else waveform & neural
        scores[:, VARIANTS:] = np.where(supported[:, VARIANTS:], scores[:, VARIANTS:], -np.inf)
    elif allowed == "filter":
        scores[:, 1:] = -np.inf
    selected = []
    for i, note in enumerate(batch.notes):
        j = int(np.argmax(scores[i]))
        if scores[i, j] < threshold:
            continue
        selected.append(
            (
                float(scores[i, j]),
                replace(
                    note, pitch=note.pitch + SHIFTS[j // VARIANTS], start=float(batch.starts[i, j])
                ),
            )
        )
    admitted: list[NoteSpan] = []
    for _, note in sorted(selected, key=lambda item: -item[0]):
        if any(n.pitch == note.pitch and abs(n.start - note.start) <= merge for n in admitted):
            continue
        admitted.append(note)
    result = []
    following: dict[int, float] = {}
    for note in sorted(admitted, key=lambda n: -n.start):
        end = min(note.end, following.get(note.pitch, note.end))
        if end > note.start:
            result.append(replace(note, end=end))
            following[note.pitch] = note.start
    return result[::-1]
