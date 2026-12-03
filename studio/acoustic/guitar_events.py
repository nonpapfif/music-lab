"""Extract single-string event features without cutting contours at decoder fragments."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

from .features import RATE, Audio
from .guitar_contour import HOP, Contour
from .note_model import NoteSpan

STEP = HOP / RATE
FEATURES = (
    "duration",
    "periodicity",
    "voiced",
    "initial",
    "peak",
    "trough",
    "final",
    "target",
    "target_error",
    "transition",
    "stair",
    "jump",
    "energy_change",
    "flux_peak",
    "unvoiced_transition",
    "return_error",
    "vibrato_rate",
    "vibrato_extent",
    "vibrato_cycles",
    "vibrato_regularity",
    "one_sided",
    "attack",
    "fragment_count",
    "target_decoded",
    "plateau_duration",
    "early_target",
    "first_stable",
)


@dataclass(frozen=True)
class Event:
    note: NoteSpan
    end: float
    values: tuple[float, ...]
    fragments: tuple[NoteSpan, ...]
    target: NoteSpan | None


def _runs(mask: Audio) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return list(zip(edges[::2], edges[1::2]))


def _attack(c: Contour, i: int) -> bool:
    if i < 8 or i + 6 >= len(c.times):
        return False
    before = float(np.median(c.energy[i - 8 : i - 2]))
    after = float(np.max(c.energy[i : i + 6]))
    peak = float(np.max(c.flux[i - 2 : i + 4]))
    local = float(np.median(c.flux[max(0, i - 20) : i - 4]))
    return after > max(1e-6, 1.6 * before) and peak > max(0.2, 2.5 * local)


def _attack_near(c: Contour, i: int) -> bool:
    return any(_attack(c, j) for j in range(max(0, i - 3), min(len(c.times), i + 4)))


def _vibrato(values: Audio) -> tuple[float, float, float, float, float]:
    # Search overlapping 0.8-1.4 second plateau windows, avoiding a single large
    # bend being counted as oscillation. Detrend with a 200ms median.
    best = (0.0, 0.0, 0.0, 0.0, 0.0)
    for left in range(0, max(1, len(values) - 100), 40):
        segment = values[left : left + 280]
        if len(segment) < 100:
            continue
        residual = segment - median_filter(segment, size=41, mode="nearest")
        peaks = find_peaks(residual, prominence=0.07, distance=round(0.09 / STEP))[0]
        if len(peaks) < 3:
            continue
        spacing = np.diff(peaks) * STEP
        rate = 1 / float(np.median(spacing))
        regular = max(0.0, 1 - float(np.std(spacing) / np.mean(spacing)))
        extent = float(np.quantile(residual, 0.95) - np.quantile(residual, 0.05))
        one_sided = float(np.mean(segment - np.round(np.median(segment)) > -0.08))
        if 2.5 <= rate <= 12 and regular * len(peaks) * extent > best[2] * best[3] * best[1]:
            best = (rate, extent, float(len(peaks)), regular, one_sided)
    return best


def events(c: Contour, notes: list[NoteSpan]) -> list[Event]:
    ordered = sorted(notes, key=lambda n: (n.start, n.pitch))
    starts = np.array([n.start for n in ordered])
    result = []
    for note in ordered:
        i = int(np.searchsorted(c.times, note.start))
        if i >= len(c.times):
            continue
        # The decoder can have short overlapping pitch fragments; widely spaced
        # sustained notes near the attack are a polyphonic warning.
        nearby = [
            n
            for n in ordered[
                max(0, int(np.searchsorted(starts, note.start - 2.6))) : np.searchsorted(
                    starts, note.start + 0.15
                )
            ]
            if n.end > note.start + 0.04 and n != note
        ]
        if any(abs(n.pitch - note.pitch) > 4 for n in nearby):
            continue
        limit = min(len(c.times), i + round(2.6 / STEP))
        candidates = np.flatnonzero(np.isfinite(c.pitch[i : min(limit, i + 16)]))
        if not len(candidates):
            continue
        start = i + int(candidates[0])
        # Stop at the first low-periodicity gap or confirmed new pick.
        end = limit
        for a, b in _runs(~np.isfinite(c.pitch[start:limit])):
            if b - a > round(0.04 / STEP):
                end = start + a
                break
        inside = ordered[
            np.searchsorted(starts, note.start + 0.055) : np.searchsorted(
                starts, float(c.times[min(end, len(c.times) - 1)])
            )
        ]
        fragments = []
        for other in inside:
            j = int(np.searchsorted(c.times, other.start))
            if _attack_near(c, j):
                end = min(end, j)
                break
            fragments.append(other)
        if end - start < 16:
            continue
        voiced = np.isfinite(c.pitch[start:end])
        if voiced.mean() < 0.8 or c.periodicity[start:end].mean() < 0.75:
            continue
        idx = np.arange(end - start)
        relative = np.interp(idx, idx[voiced], c.pitch[start:end][voiced]) - note.pitch
        relative = median_filter(relative, size=3, mode="nearest")
        initial = float(np.median(relative[: min(8, len(relative))]))
        if abs(initial) > 0.65:
            continue
        velocity = abs(np.gradient(median_filter(relative, size=5, mode="nearest"))) / STEP
        plateaus = [(a, b) for a, b in _runs(velocity < 4) if b - a >= 8]
        levels = [(a, b, float(np.median(relative[a:b]))) for a, b in plateaus]
        displaced = [(a, b, v) for a, b, v in levels if a >= 5 and abs(v - initial) >= 0.45]
        target_a, target_b, target_value = max(
            displaced, key=lambda p: abs(p[2] - initial), default=(0, 0, initial)
        )
        earlier = [b for a, b, v in levels if b <= target_a and abs(v - initial) < 0.25]
        transition_start = max(earlier, default=0)
        moving = relative[transition_start:target_a]
        transition = (target_a - transition_start) * STEP
        if len(moving):
            stair = float(np.mean(abs(moving - np.round(moving)) <= 0.2))
            jump = float(np.max(abs(np.diff(np.r_[initial, moving, target_value]))))
            a, b = start + transition_start, start + target_a
            energy_change = float(np.log((c.energy[min(b, end - 1)] + 1e-8) / (c.energy[a] + 1e-8)))
            flux_peak = float(
                np.max(c.flux[a : b + 1]) / max(0.05, float(np.median(c.flux[start:end])))
            )
            unvoiced = float(np.mean(~voiced[transition_start:target_a]))
        else:
            stair = jump = energy_change = flux_peak = unvoiced = 0.0
        final = float(np.median(relative[-min(12, len(relative)) :]))
        target_pitch = note.pitch + round(target_value)
        target = next(
            (
                n
                for n in fragments
                if n.pitch == target_pitch
                and abs(n.start - float(c.times[start + target_a])) < 0.16
            ),
            None,
        )
        before = float(np.median(c.energy[max(0, i - 10) : max(1, i - 2)]))
        contrast = float(
            np.log((float(np.max(c.energy[i : min(i + 8, len(c.times))])) + 1e-8) / (before + 1e-8))
        )
        values = (
            (end - start) * STEP,
            float(c.periodicity[start:end].mean()),
            float(voiced.mean()),
            initial,
            float(np.quantile(relative, 0.95)),
            float(np.quantile(relative, 0.05)),
            final,
            target_value,
            abs(target_value - round(target_value)),
            transition,
            stair,
            jump,
            energy_change,
            flux_peak,
            unvoiced,
            abs(final - initial),
            *_vibrato(relative),
            contrast,
            float(len(fragments)),
            float(target is not None),
            (target_b - target_a) * STEP,
            target_a * STEP,
            (levels[0][1] - levels[0][0]) * STEP if levels else 0.0,
        )
        result.append(
            Event(note, min(float(c.times[-1]), end * STEP), values, tuple(fragments), target)
        )
    return result


def merge_bend(notes: list[NoteSpan], event: Event) -> list[NoteSpan] | None:
    """Change only the anchor and confirmed unpicked in-event fragments."""
    if event.note not in notes:
        return None
    removed = {
        n
        for n in event.fragments
        if abs(n.pitch - event.note.pitch) <= 3
        and n.start > event.note.start
        and n.end <= event.end + 0.06
    }
    end = max(event.note.end, event.end)
    if any(
        n != event.note and n not in removed and n.start < end and n.end > event.note.start + 0.04
        for n in notes
    ):
        return None
    return sorted(
        [replace(n, end=end) if n == event.note else n for n in notes if n not in removed],
        key=lambda n: (n.start, n.pitch),
    )


def extend_sustained_bend(event: Event, c: Contour, notes: list[NoteSpan]) -> Event:
    """Permit a confirmed held target past the feature window, never a new attack.

    Protocol exercise bends can sustain a target for several seconds. The
    classifier still sees the original bounded event; extending the merge is
    a separate conservative decision using the unbroken target contour.
    """
    values = dict(zip(FEATURES, event.values))
    amount = round(values["target"])
    if amount not in (1, 2) or values["duration"] < 2.5 or values["target_error"] > 0.3:
        return event
    targets = [
        n
        for n in event.fragments
        if n.pitch == event.note.pitch + amount
        and n.end > event.end + 0.06
        and n.end <= event.note.start + 12
    ]
    if len(targets) != 1:
        return event
    fragment = targets[0]
    if any(
        n != event.note
        and n != fragment
        and n.start >= event.end - 0.04
        and n.start < fragment.end
        and n.end > event.end
        for n in notes
    ):
        return event
    left = int(np.searchsorted(c.times, event.end))
    right = int(np.searchsorted(c.times, fragment.end - 0.035))
    if right <= left:
        return event
    pitch = c.pitch[left:right]
    voiced = np.isfinite(pitch)
    if (
        voiced.mean() < 0.93
        or c.periodicity[left:right].mean() < 0.85
        or np.any([b - a > round(0.04 / STEP) for a, b in _runs(~voiced)])
        or np.quantile(abs(pitch[voiced] - fragment.pitch), 0.95) > 0.4
        or any(_attack(c, i) for i in range(left, right))
    ):
        return event
    return replace(event, end=fragment.end)
