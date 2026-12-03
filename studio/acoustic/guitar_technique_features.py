"""Compact pitch-motion and articulation features on detected guitar note spans."""

from dataclasses import dataclass

import numpy as np
from scipy import signal

from acoustic.features import RATE, Audio
from acoustic.note_model import NoteSpan

HOP = 220
WINDOW = 1024
FEATURES = (
    "pitch",
    "duration",
    "periodicity",
    "continuity",
    "initial",
    "range",
    "rise",
    "fall",
    "monotonicity",
    "vibrato_amplitude",
    "vibrato_fit",
    "vibrato_cycles",
    "decay_80",
    "decay_160",
    "decay_300",
    "crest",
    "brightness",
    "late_brightness",
    "attack_flux",
    "preceding_energy",
    "pitch_gap",
)


@dataclass(frozen=True)
class Candidate:
    note: NoteSpan
    features: tuple[float, ...]


def _db_ratio(a: float, b: float) -> float:
    return float(np.clip(20 * np.log10(max(a, 1e-8) / max(b, 1e-8)), -70, 70))


def _rms(x: Audio) -> float:
    return float(np.sqrt(np.mean(x**2))) if len(x) else 0.0


def _frame_features(
    x: Audio, start: float, end: float, pitch: int
) -> tuple[Audio, Audio, Audio, Audio, Audio]:
    # Direct autocorrelation with a pitch-local search avoids dominant harmonics
    # shifting the contour by octaves. Normalization accounts for overlap length.
    a = max(0, round((start - 0.05) * RATE))
    b = min(len(x), round(end * RATE))
    segment = x[a:b]
    padded = np.pad(segment, (WINDOW // 2, WINDOW // 2))
    raw = np.lib.stride_tricks.sliding_window_view(padded, WINDOW)[::HOP]
    raw = raw - raw.mean(axis=1, keepdims=True)
    times = (a + np.arange(len(raw)) * HOP) / RATE
    energy = np.sqrt(np.mean(raw**2, axis=1))
    fft = np.fft.rfft(raw, n=2 * WINDOW, axis=1)
    corr = np.fft.irfft(abs(fft) ** 2, n=2 * WINDOW, axis=1)[:, :WINDOW]
    f0 = 440 * 2 ** ((pitch - 69) / 12)
    lo = max(2, int(RATE / (f0 * 2 ** (5 / 12))))
    hi = min(WINDOW // 2, int(np.ceil(RATE / (f0 * 2 ** (-5 / 12)))))
    lags = np.arange(max(lo - 1, 1), hi + 2)
    power = np.cumsum(np.pad(raw**2, ((0, 0), (1, 0))), axis=1)
    norm = np.sqrt(power[:, WINDOW - lags] * (power[:, -1:] - power[:, lags]))
    coeff = corr[:, lags] / np.maximum(norm, 1e-12)
    # Ignore maxima at the search boundary: they can be tails of distant peaks.
    i = np.argmax(coeff[:, 1:-1], axis=1) + 1
    rows = np.arange(len(raw))
    left, center, right = coeff[rows, i - 1], coeff[rows, i], coeff[rows, i + 1]
    delta = 0.5 * (left - right) / np.minimum(left - 2 * center + right, -1e-10)
    valid = (center >= left) & (center >= right) & (np.abs(delta) < 1)
    pitches = 12 * np.log2(RATE / (lags[i] + np.clip(delta, -0.5, 0.5)) / f0)
    periodicity = np.where(valid, center, 0)
    spectra = abs(np.fft.rfft(raw * np.hanning(WINDOW), axis=1)) ** 2
    hz = np.fft.rfftfreq(WINDOW, 1 / RATE)
    bright = spectra[:, hz >= 1800].sum(axis=1) / np.maximum(spectra.sum(axis=1), 1e-12)
    return times, energy, pitches, periodicity, bright


def _vibrato(p: Audio) -> tuple[float, float, float]:
    """Best sinusoidal fit after removing a linear pitch trend."""
    if len(p) < 24:
        return 0.0, 0.0, 0.0
    best = (0.0, 0.0, 0.0)
    # A bend followed by vibrato can have a stable oscillating subsection.
    for size in sorted({min(len(p), n) for n in (35, 55, 80)}):
        for start in range(0, len(p) - size + 1, 8):
            y = signal.detrend(p[start : start + size])
            t = np.arange(size) * HOP / RATE
            if np.std(y) < 0.025:
                continue
            for hz in np.arange(3.0, 10.1, 0.5):
                if hz * size * HOP / RATE < 1.65:
                    continue
                design = np.column_stack((np.sin(2 * np.pi * hz * t), np.cos(2 * np.pi * hz * t)))
                fit = np.linalg.lstsq(design, y, rcond=None)[0]
                amplitude = float(np.linalg.norm(fit))
                explained = float(np.clip(1 - np.sum((y - design @ fit) ** 2) / np.sum(y**2), 0, 1))
                if amplitude * explained > best[0] * best[1]:
                    best = amplitude, explained, float(hz * size * HOP / RATE)
    return best


def candidates(x: Audio, notes: list[NoteSpan]) -> list[Candidate]:
    """Compute features without using annotation times, pitches or techniques."""
    result = []
    seconds = len(x) / RATE
    ordered = sorted(notes, key=lambda n: (n.start, n.pitch, n.end))
    for j, note in enumerate(ordered):
        if not 40 <= note.pitch <= 88 or note.end - note.start < 0.055:
            continue
        # Reject clearly polyphonic starts. A bent or vibrating note may have
        # been split into adjacent nearby pitches by the note decoder.
        neighbors = ordered[max(0, j - 10) : j + 11]
        if any(
            other is not note
            and abs(other.pitch - note.pitch) > 4
            and min(other.end, note.end, note.start + 0.12) - max(other.start, note.start) > 0.055
            for other in neighbors
        ):
            continue
        previous = max(
            (n for n in neighbors if n.start < note.start - 0.045),
            key=lambda n: n.start,
            default=None,
        )
        following = min(
            (n.start for n in neighbors if n.start > note.start + 0.045),
            default=seconds,
        )
        # Do not measure the attack/decay of the following note as this note.
        energy_end = min(seconds, following - 0.015, note.start + 0.34)
        motion_end = min(seconds, note.end + 0.025, note.start + 1.35)
        end = max(motion_end, energy_end)
        if end <= note.start + 0.04:
            continue
        t, e, p, q, brightness = _frame_features(x, note.start, end, note.pitch)
        local = t - note.start
        early = (local >= 0.0) & (local <= 0.075)
        if not np.any(early):
            continue
        peak = float(np.max(e[early]))
        if peak < 1e-5:
            continue
        motion = (local >= 0.025) & (t <= motion_end) & (e > 0.10 * peak) & (q >= 0.70)
        usable = np.flatnonzero(motion)
        runs = np.split(usable, np.flatnonzero(np.diff(usable) > 1) + 1)
        best_run = max(runs, key=len)
        curve = p[best_run]
        if len(curve) >= 5:
            curve = signal.medfilt(curve, kernel_size=3)
            initial = float(np.median(curve[: min(6, len(curve))]))
            lo, hi = np.quantile(curve, [0.05, 0.95])
            rise, fall = max(0.0, float(hi - initial)), max(0.0, float(initial - lo))
            extent = float(hi - lo)
            motion_direction = abs(float(curve[-1] - curve[0])) / max(
                float(np.sum(abs(np.diff(curve)))), 0.001
            )
            amp, fit, cycles = _vibrato(curve)
        else:
            initial = 9.0
            extent = rise = fall = motion_direction = amp = fit = cycles = 0.0
        decay = []
        for left, right in ((0.08, 0.12), (0.16, 0.2), (0.28, 0.33)):
            mask = (local >= left) & (local <= right) & (t <= energy_end)
            decay.append(_db_ratio(peak, float(np.median(e[mask]))) if np.any(mask) else -70.0)
        start_i = round(note.start * RATE)
        a = max(0, start_i - round(RATE * 0.04))
        b = min(len(x), start_i + round(RATE * 0.05))
        attack = x[a:b]
        cre = _db_ratio(float(np.max(abs(attack))), _rms(attack)) if len(attack) else 0.0
        late = (local >= 0.065) & (local <= 0.15) & (t <= energy_end)
        pred = _rms(x[a:start_i])
        high = np.diff(attack)
        attack_flux = _db_ratio(_rms(high), _rms(attack))
        gap = note.pitch - previous.pitch if previous and note.start - previous.end < 0.10 else 0
        values = (
            float(note.pitch),
            note.end - note.start,
            float(np.mean(q[best_run])) if len(best_run) else 0.0,
            float(
                len(best_run) / max(1, int(np.count_nonzero((local >= 0.025) & (t <= motion_end))))
            ),
            initial,
            extent,
            rise,
            fall,
            motion_direction,
            amp,
            fit,
            cycles,
            *decay,
            cre,
            float(np.median(brightness[early])),
            float(np.median(brightness[late])) if np.any(late) else -1.0,
            attack_flux,
            _db_ratio(pred, peak),
            float(gap),
        )
        result.append(Candidate(note, tuple(values)))
    return result
