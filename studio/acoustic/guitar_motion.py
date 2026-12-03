"""Pitch-contour and excitation features without changing decoded notes."""

from collections.abc import Iterator
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy import signal

from acoustic.features import RATE, Audio
from acoustic.guitar_technique_features import HOP, _db_ratio, _frame_features, _rms
from acoustic.note_model import NoteSpan

FRAME_SECONDS = HOP / RATE


@dataclass(frozen=True)
class Motion:
    note: NoteSpan
    values: dict[str, float]


def _runs(mask: np.ndarray) -> list[np.ndarray]:
    indices = np.flatnonzero(mask)
    return list(np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1))


def _oscillation(curve: Audio) -> tuple[float, float, float, float]:
    # Fit multiple windows, including slower vibrato. Cycle count and alternating
    # extrema distinguish persistent pitch modulation from a single pitch ramp.
    best = (0.0, 0.0, 0.0, 0.0)
    for length in sorted({min(len(curve), n) for n in (45, 75, 120, 180, 240)}):
        if length < 35:
            continue
        t = np.arange(length) * FRAME_SECONDS
        for a in range(0, len(curve) - length + 1, max(8, length // 4)):
            y = signal.detrend(curve[a : a + length])
            if np.std(y) < 0.025:
                continue
            freq = np.arange(2.0, 12.1, 0.25)
            freq = freq[freq * length * FRAME_SECONDS >= 3.0]
            if not len(freq):
                continue
            phase = 2 * np.pi * freq[:, None] * t
            basis = np.stack((np.sin(phase), np.cos(phase)), axis=2)
            # Solve every two-dimensional fit in parallel.
            gram = basis.transpose(0, 2, 1) @ basis
            coeff = np.linalg.solve(gram, (basis.transpose(0, 2, 1) @ y)[:, :, None])[:, :, 0]
            fit = np.sum((basis @ coeff[:, :, None])[:, :, 0] * y, axis=1) / np.sum(y**2)
            amp = np.linalg.norm(coeff, axis=1)
            k = int(np.argmax(amp * np.maximum(fit, 0) ** 2))
            cycles = float(freq[k] * length * FRAME_SECONDS)
            peaks = signal.find_peaks(y, prominence=max(0.035, amp[k] * 0.65))[0]
            troughs = signal.find_peaks(-y, prominence=max(0.035, amp[k] * 0.65))[0]
            alternations = min(len(peaks), len(troughs)) / max(cycles, 1)
            candidate = (float(amp[k]), float(fit[k]), cycles, float(alternations))
            if candidate[0] * candidate[1] ** 2 > best[0] * best[1] ** 2:
                best = candidate
    return best


def step_features(x: Audio, note: NoteSpan, gap: int) -> dict[str, float]:
    """Check that a separate prior pitch actually sounds before the pitch step."""
    t, e, p, q, _ = _frame_features(
        x, max(0.0, note.start - 0.09), min(len(x) / RATE, note.start + 0.12), note.pitch
    )
    pre = (t >= note.start - 0.075) & (t <= note.start - 0.025) & (q >= 0.85)
    post = (t >= note.start + 0.025) & (t <= note.start + 0.075) & (q >= 0.85)
    if not np.any(pre) or not np.any(post):
        return {"step_anchor": 10.0, "step_speed": 0.0, "step_energy": -70.0}
    valid = (q[:-1] >= 0.85) & (q[1:] >= 0.85)
    speed = abs(np.diff(p))[valid]
    return {
        "step_anchor": float(abs(np.median(p[pre]) + gap)),
        "step_speed": float(np.max(speed)) if len(speed) else 0.0,
        "step_energy": _db_ratio(float(np.median(e[pre])), float(np.max(e[post]))),
    }


def motions(
    x: Audio, notes: list[NoteSpan], selected: set[NoteSpan] | None = None
) -> Iterator[Motion]:
    ordered = sorted(notes, key=lambda n: (n.start, n.pitch))
    for i, note in enumerate(ordered):
        if selected is not None and note not in selected:
            continue
        if not 40 <= note.pitch <= 88 or note.end - note.start < 0.075:
            continue
        near = ordered[max(0, i - 10) : i + 11]
        if any(
            n is not note
            and abs(n.pitch - note.pitch) > 4
            and min(n.end, note.end, note.start + 0.15) - max(n.start, note.start) > 0.06
            for n in near
        ):
            continue
        # Decode splits a bend at the nearest MIDI pitches. Examine the continuous
        # acoustic contour across those boundaries, but not across unrelated notes.
        stop = min(len(x) / RATE, note.start + 2.6)
        distant = [
            n.start for n in near if n.start > note.start + 0.06 and abs(n.pitch - note.pitch) > 4
        ]
        if distant:
            stop = min(stop, min(distant))
        stop = min(stop, max(note.end + 0.12, note.start + 0.7))
        # Nearby target candidates may continue the original sounding string.
        for n in near:
            if (
                n is not note
                and note.start + 0.05 < n.start <= stop
                and abs(n.pitch - note.pitch) <= 4
            ):
                stop = min(note.start + 2.6, len(x) / RATE, max(stop, n.end + 0.04))
        if stop <= note.start + 0.08:
            continue
        t, e, p, q, _ = _frame_features(x, note.start, stop, note.pitch)
        local = t - note.start
        early = (local >= 0) & (local < 0.09)
        if not np.any(early) or np.max(e[early]) < 1e-6:
            continue
        peak = float(np.max(e[early]))
        p = signal.medfilt(p, 3)
        usable = (local >= 0.015) & (e > peak * 0.075) & (q >= 0.85)
        # A substantial abrupt pitch jump is a separate pitched excitation, not a bend.
        jump = np.r_[False, abs(np.diff(p)) > 0.53]
        spans = _runs(usable & ~jump)
        run = next((r for r in spans if len(r) >= 7 and local[r[0]] <= 0.10), None)
        if run is None:
            continue
        curve = p[run]
        initial = float(np.median(curve[: min(5, len(curve))]))
        low, high = np.quantile(curve, [0.03, 0.97])
        final = float(np.median(curve[-min(7, len(curve)) :]))
        rise, fall = float(high - initial), float(initial - low)
        end = float(t[run[-1]])
        amp, fit, cycles, alternations = _oscillation(curve)
        peak_idx = int(np.argmax(curve))
        rise_indices = np.flatnonzero(curve >= initial + 0.85 * max(rise, 0.01))
        fall_indices = np.flatnonzero(curve <= initial - 0.85 * max(fall, 0.01))
        rise_time = float(t[run[rise_indices[0]]] - note.start) if len(rise_indices) else 3.0
        fall_time = float(t[run[fall_indices[0]]] - note.start) if len(fall_indices) else 3.0
        intermediate = (curve >= initial + 0.2 * max(rise, 0.01)) & (
            curve <= initial + 0.8 * max(rise, 0.01)
        )
        crossing = float(np.count_nonzero(intermediate) * FRAME_SECONDS)

        settle = float(np.mean(abs(curve[peak_idx:] - high) <= 0.20))
        motion = float(np.sum(abs(np.diff(curve))))
        # Measure broadband attack contrast at the decoded note onset. Normalize
        # the residual (sample differences) by local signal energy.
        width = round(0.012 * RATE)
        pos = round(note.start * RATE)
        offsets = range(-3, 5)
        frames = [x[max(0, pos + j * width) : max(0, pos + (j + 1) * width)] for j in offsets]
        rms = [_rms(frame) for frame in frames]
        bright = [_db_ratio(_rms(np.diff(frame)), _rms(frame)) for frame in frames]
        previous = max(
            (n for n in near if n.start < note.start - 0.045), key=lambda n: n.start, default=None
        )
        gap = note.pitch - previous.pitch if previous else 0
        step = step_features(x, note, gap) if previous and 1 <= abs(gap) <= 4 else {}
        values = {
            "pitch": float(note.pitch),
            "duration": note.end - note.start,
            "initial": initial,
            "rise": max(0.0, rise),
            "fall": max(0.0, fall),
            "high": float(high),
            "low": float(low),
            "final": final,
            "range": float(high - low),
            "periodicity": float(np.mean(q[run])),
            "length": end - float(t[run[0]]),
            "motion_end": end,
            "monotonic": abs(final - initial) / max(motion, 1e-5),
            "settle": settle,
            "apex_time": float(t[run[peak_idx]] - note.start),
            "rise_time": rise_time,
            "fall_time": fall_time,
            "crossing": crossing,
            "return": float(high - final),
            "vib_amp": amp,
            "vib_fit": fit,
            "vib_cycles": cycles,
            "alternations": alternations,
            "attack": _db_ratio(max(rms[3:6]), max(rms[:3])),
            "attack_bright": max(bright[2:6]) - float(np.median(bright[:2])),
            **step,
            "previous_gap": float(gap),
            "previous_end_gap": note.start - previous.end if previous else 10.0,
            "previous_start": previous.start if previous else -1.0,
            "previous_pitch": float(previous.pitch) if previous else -1.0,
        }
        yield Motion(note, values)


MOTION_METHOD = "guitar-motion-v2"
# The active set is reduced only by the predeclared independent acceptance gate.
# Only pull-off passed the independent human and exact-clock precision gates.
MOTION_KINDS = frozenset({"pull_off"})
LEGATO_POLICIES = {
    "hammer_on": {
        "gap": 0.04,
        "anchor": 0.3,
        "range": 0.6,
        "periodicity": 0.99,
        "attack": 1.0,
        "bright": 4.0,
        "duration": 0.15,
        "step_anchor": 0.2,
        "step_energy": -12.0,
        "step_speed": 0.25,
    },
    "pull_off": {
        "gap": 0.06,
        "anchor": 0.15,
        "range": 0.15,
        "periodicity": 0.99,
        "attack": 1.0,
        "bright": 4.0,
        "duration": 0.25,
    },
}


def legato_pass(f: dict[str, float], kind: str, p: dict[str, float]) -> bool:
    direction = 1 if kind == "hammer_on" else -1
    return (
        1 <= direction * f["previous_gap"] <= 4
        and abs(f["previous_end_gap"]) <= p["gap"]
        and abs(f["initial"]) <= p["anchor"]
        and f["range"] <= p["range"]
        and f["periodicity"] >= p["periodicity"]
        and f["attack"] <= p["attack"]
        and f["attack_bright"] <= p["bright"]
        and f["duration"] >= p["duration"]
        and (
            "step_anchor" not in p
            or (
                f.get("step_anchor", 10.0) <= p["step_anchor"]
                and f.get("step_energy", -70.0) >= p["step_energy"]
                and f.get("step_speed", 0.0) >= p["step_speed"]
            )
        )
    )


def motion_marks(
    items: Iterator[Motion],
    notes: list[NoteSpan],
    kinds: frozenset[str] = MOTION_KINDS,
) -> list[dict[str, Any]]:
    result = []
    for item in items:
        note, f = item.note, item.values
        base = {**asdict(note), "score": 1.0, "method": MOTION_METHOD}
        base["motion_end"] = f["motion_end"]
        if "vibrato" in kinds and (
            abs(f["initial"]) <= 0.2
            and f["periodicity"] >= 0.93
            and f["vib_amp"] >= 0.05
            and f["vib_fit"] >= 0.7
            and f["vib_cycles"] >= 3
            and f["alternations"] >= 0.55
            and f["attack"] >= 3
        ):
            result.append({**base, "kind": "vibrato"})
        amount = round(f["high"])
        release = abs(f["final"]) <= 0.5
        if "bend" in kinds and (
            abs(f["initial"]) <= 0.55
            and f["periodicity"] >= 0.97
            and f["rise"] >= 0.7
            and 1 <= amount <= 2
            and abs(f["high"] - amount) <= 0.4
            and f["attack"] >= 6
            and f.get("crossing", 0.0) >= 0.05
            and (release or (f.get("rise_time", 0.0) >= 0.12 and f["return"] <= 0.25))
        ):
            result.append({**base, "kind": "bend", "amount": amount, "release": release})
        delta = round(f["final"])
        if "slide" in kinds and (
            abs(f["initial"]) <= 0.2
            and f["periodicity"] >= 0.93
            and f["range"] >= 1.5
            and f["monotonic"] >= 0.7
            and f["apex_time"] <= 0.5
            and f["attack"] >= -6
            and abs(delta) >= 1
            and abs(f["final"] - delta) <= 0.35
        ):
            later = sorted(
                (n for n in notes if note.start + 0.04 < n.start <= f["motion_end"] + 0.05),
                key=lambda n: n.start,
            )
            if later and later[0].pitch == note.pitch + delta and later[0].start <= note.end + 0.06:
                result.append(
                    {
                        **base,
                        "kind": "slide",
                        "target_pitch": later[0].pitch,
                        "target_start": later[0].start,
                    }
                )
        for kind, policy in LEGATO_POLICIES.items():
            if kind in kinds and legato_pass(f, kind, policy):
                result.append(
                    {
                        **base,
                        "kind": kind,
                        "target_pitch": note.pitch,
                        "target_start": note.start,
                        "source_pitch": int(f["previous_pitch"]),
                        "source_start": f["previous_start"],
                    }
                )
    return result
