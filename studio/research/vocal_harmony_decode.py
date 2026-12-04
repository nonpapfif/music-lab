"""Experimental vocal harmony decoders; no change to the production note path."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import median_filter

from acoustic.features import RATE, Audio
from acoustic.note_model import BasicPitch, NoteSpan

HOP = 220
DT = HOP / RATE
WINDOW = 2048
FFT = 8192
PITCHES = np.arange(36.0, 88.01, 0.2)
FREQUENCIES = 440 * 2 ** ((PITCHES - 69) / 12)
HARMONICS = np.arange(1, 9)
BINS = np.rint(FREQUENCIES[:, None] * HARMONICS * FFT / RATE).astype(int)
SCALES = {"major": (0, 2, 4, 5, 7, 9, 11), "minor": (0, 2, 3, 5, 7, 8, 10)}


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


def multi_pitch(power: Audio, count: int, threshold: float) -> tuple[Audio, Audio]:
    residual = power.copy()
    pitches = np.full((len(power), count), np.nan)
    scores = np.zeros_like(pitches)
    frame = np.arange(len(power))
    initial = salience(residual)
    best = initial.max(axis=1)
    noise = np.median(power[:, 20:1000], axis=1)
    for i in range(count):
        strengths = initial if i == 0 else salience(residual)
        p = strengths.argmax(axis=1)
        value = strengths[frame, p]
        valid = (
            (value >= threshold * best)
            & (value > 12 * noise)
            & (value > max(1e-4, float(np.max(best)) * 0.015))
        )
        pitches[valid, i] = PITCHES[p[valid]]
        scores[valid, i] = value[valid] / np.maximum(best[valid], 1e-9)
        # Remove the main lobe of each selected partial; higher partials have
        # a wider pitch-modulation band than the fundamental.
        for h in range(len(HARMONICS)):
            centers = BINS[p, h]
            for k in range(-7, 8):
                indices = np.clip(centers + k, 0, residual.shape[1] - 1)
                residual[frame, indices] *= 0.06 if abs(k) <= 4 else 0.4
    return pitches, scores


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


def track_notes(
    tracks: Audio,
    scores: Audio,
    minimum: int = 9,
    gap: int = 3,
) -> list[Note]:
    notes = []
    for m in range(36, 89):
        mask = abs(tracks - m) < 0.5
        active = mask.any(axis=1)
        # Fill brief inactive gaps, then remove note-like fragments shorter
        # than the minimum without extending the ends of the recording.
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


def lead_track(power: Audio) -> tuple[Audio, list[Note]]:
    pitches, scores = multi_pitch(power, 1, 0.0)
    # Median smoothing only inside voiced regions; do not invent voiced frames.
    p = pitches[:, 0].copy()
    voiced = np.isfinite(p)
    if voiced.any():
        interpolated = np.interp(np.arange(len(p)), np.flatnonzero(voiced), p[voiced])
        p[voiced] = median_filter(interpolated, size=5)[voiced]
    return p, track_notes(p[:, None], scores, 8)


def primary_lead(basic: list[Note], dsp: list[Note], rule: str) -> list[Note]:
    """Alternative monophonic lead estimate using the BP note scores."""
    if rule == "dsp":
        return dsp
    frames = round(max([n.end for n in basic + dsp], default=0.0) / DT) + 1
    pitch = np.full(frames, np.nan)
    confidence = np.zeros(frames)
    if rule == "hybrid":
        for n in dsp:
            a, b = round(n.start / DT), round(n.end / DT)
            pitch[a:b] = n.pitch
            confidence[a:b] = n.score
    for n in sorted(basic, key=lambda n: n.score):
        a, b = round(n.start / DT), round(n.end / DT)
        if rule == "hybrid" and n.score < 0.6:
            # Retain a strong DSP pitch when a weak BP note is probably bleed.
            mask = ~np.isfinite(pitch[a:b])
            pitch[a:b][mask] = n.pitch
            confidence[a:b][mask] = n.score
        else:
            pitch[a:b] = n.pitch
            confidence[a:b] = n.score
    return track_notes(pitch[:, None], confidence[:, None], 7)


def interval(note: Note, lead: list[Note]) -> int | None:
    overlaps = [(max(0.0, min(note.end, n.end) - max(note.start, n.start)), n.pitch) for n in lead]
    weight = sum(v for v, _ in overlaps)
    if weight <= 0:
        return None
    pitch = sum(overlap * p for overlap, p in overlaps) / weight
    return round(note.pitch - pitch)


def degree(pitch: float, key: dict[str, Any]) -> int:
    return (round(pitch) - key["root"]) % 12


def diatonic_shift(lead: int, step: int, key: dict[str, Any]) -> int:
    scale = SCALES[key["mode"]]
    root = key["root"]
    octave, pc = divmod(lead - root, 12)
    index = min(range(7), key=lambda j: abs(scale[j] - pc))
    q, r = divmod(octave * 7 + index + step, 7)
    return root + q * 12 + scale[r] - lead


def stream_notes(notes: list[Note], lead: list[Note]) -> list[list[Note]]:
    # Greedy non-overlapping tracks, preserving pitch proximity. A track is
    # not a singer identity when lines cross or disappear.
    streams: list[list[Note]] = []
    for n in sorted(notes, key=lambda n: (n.start, n.pitch)):
        candidates = [
            (abs(s[-1].pitch - n.pitch) + min(2.0, n.start - s[-1].end), i)
            for i, s in enumerate(streams)
            if s[-1].end <= n.start + 0.025
        ]
        if candidates:
            _, i = min(candidates)
            streams[i].append(n)
        else:
            streams.append([n])
    return streams


def section_spans(notes: list[Note]) -> list[tuple[float, float]]:
    sections: list[tuple[float, float]] = []
    for n in sorted(notes, key=lambda n: n.start):
        if sections and n.start - sections[-1][1] <= 1.0:
            sections[-1] = (sections[-1][0], max(sections[-1][1], n.end))
        else:
            sections.append((n.start, n.end))
    return [(a, b) for a, b in sections if b - a >= 0.5]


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


class Evidence:
    def __init__(self, model: BasicPitch, lead: Audio, backing: Audio, mixed: bool = False):
        self.mixed = mixed
        self.duration = len(backing) / RATE
        self.lead_base = [
            Note(n.start, n.end, float(n.pitch), n.score)
            for n in model.predict(lead, family="vocals")
        ]
        self.baseline = [
            Note(n.start, n.end, float(n.pitch), n.score)
            for n in model.predict(backing, family="vocals")
        ]
        self.raw = spectrum(lead)
        self.lead_f0, self.lead = lead_track(self.raw)
        if mixed:
            # B0 single-stem proxy: select the strongest overlapping BP note
            # as lead, keeping other concurrent BP notes as backing.
            base_f0 = np.full(len(self.raw), np.nan)
            confidence = np.zeros(len(self.raw))
            for n in sorted(self.lead_base, key=lambda n: n.score):
                a, b = round(n.start / DT), round(n.end / DT)
                base_f0[a:b] = n.pitch
                confidence[a:b] = n.score
            self.lead_base = track_notes(base_f0[:, None], confidence[:, None], 7)
            self.baseline = reject_lead(self.baseline, base_f0)
        self.backing = backing if mixed else subtract_leakage(backing, lead)
        self.power = spectrum(self.backing)
        self.strength = salience(self.power)
        if mixed:
            # Suppress partials of the predominant voice in the mixed vocal.
            for i, p in enumerate(self.lead_f0):
                if np.isfinite(p):
                    bins = BINS[int(np.argmin(abs(PITCHES - p)))]
                    for b in bins:
                        self.power[i, max(0, b - 5) : b + 6] *= 0.05
            self.strength = salience(self.power)
        self.activity, self.attacks, self.step = model._activations(self.backing)
        self.dsp: dict[float, tuple[Audio, Audio]] = {}

    def decode(
        self,
        kind: str,
        frame: float = 0.29,
        onset: float = 0.52,
        minimum: int = 7,
        dsp_threshold: float = 0.26,
        verify: float = 0.3,
        lead_rule: str = "dsp",
    ) -> tuple[list[Note], list[Note]]:
        if kind == "B0":
            return self.lead_base, self.baseline
        if kind in ("A2", "A3") and dsp_threshold not in self.dsp:
            if 0.0 not in self.dsp:
                self.dsp[0.0] = multi_pitch(self.power, 4, 0.0)
            pitches, scores = self.dsp[0.0]
            self.dsp[dsp_threshold] = np.where(scores >= dsp_threshold, pitches, np.nan), scores
        if kind == "A2":
            p, s = self.dsp[dsp_threshold]
            notes = track_notes(p, s, minimum)
        else:
            spans = BasicPitch._decode(
                self.activity, self.attacks, len(self.backing), self.step, frame, onset, minimum
            )
            notes = refine(spans, self.strength, self.duration)
            if kind == "A3":
                p, _ = self.dsp[dsp_threshold]
                notes = [
                    n
                    for n in notes
                    if np.mean(
                        (
                            abs(
                                p[max(0, round(n.start / DT)) : max(1, round(n.end / DT))] - n.pitch
                            )
                            < 0.75
                        ).any(axis=1)
                    )
                    >= verify
                ]
            if self.mixed:
                notes = reject_lead(notes, self.lead_f0)
        return primary_lead(self.lead_base, self.lead, lead_rule), notes


def reject_lead(notes: list[Note], lead_f0: Audio) -> list[Note]:
    out = []
    for n in notes:
        a, b = max(0, round(n.start / DT)), min(len(lead_f0), round(n.end / DT))
        if b > a and np.mean(abs(lead_f0[a:b] - n.pitch) < 0.55) >= 0.5:
            continue
        out.append(n)
    return out


def mantra_candidate(
    lead: list[Note],
    backing: list[Note],
    key: dict[str, Any],
    minimum_fit: float = 0.5,
) -> dict[str, Any]:
    # Match frame-paired pitch tracks rather than treating independent choir
    # lines as harmonizer settings. Each possible shift gets its own support.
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
    if not len(voiced):
        return {"mode": "chromatic", "key": key, "voices": []}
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
        for fit, shift, hits, target in choices:
            new = hits & ~explained[np.arange(len(voiced)), np.clip(target, 0, 127)]
            if fit < minimum_fit or new.mean() < minimum_fit * 0.8:
                continue
            explained[np.arange(len(voiced))[new], target[new]] = True
            selected.append({"shift": shift, "fit": fit})
            if len(selected) == 4:
                break
        # Prefer the simpler chromatic hypothesis on ties.
        results[mode] = (
            float(explained.sum() / max(1, int(active[voiced].sum()))) - 0.035 * len(selected),
            selected,
        )
    mode = max(results, key=lambda m: results[m][0] + (0.01 if m == "chromatic" else 0.0))
    return {"mode": mode, "key": key, "voices": results[mode][1]}


def frame_f1(reference: list[Note], estimated: list[Note], duration: float) -> float:
    def mask(notes: list[Note]) -> NDArray[np.bool_]:
        out = np.zeros((int(duration / DT) + 1, 128), bool)
        for n in notes:
            out[max(0, round(n.start / DT)) : round(n.end / DT), round(n.pitch)] = True
        return out

    a, b = mask(reference), mask(estimated)
    return float(2 * int((a & b).sum()) / max(1, int(a.sum() + b.sum())))
