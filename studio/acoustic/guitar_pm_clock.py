"""Independent pick-attack timing evidence for conservative palm-mute cues."""

import numpy as np

from acoustic.features import RATE, Audio
from acoustic.note_model import NoteSpan


def attack_anchors(x: Audio, note: NoteSpan) -> dict[str, float]:
    """Short energy-ramp crossings, relative to the decoded note clock.

    No label or score-grid time is used to estimate the audible attack.
    """
    width = round(0.004 * RATE)
    hop = round(0.002 * RATE)
    start = max(0, round((note.start - 0.085) * RATE))
    end = min(len(x), round((note.start + 0.085) * RATE))
    if end - start < width:
        return {}
    samples = np.lib.stride_tricks.sliding_window_view(x[start:end], width)[::hop]
    energy = np.sqrt(np.mean(samples**2, axis=1))
    times = (start + np.arange(len(energy)) * hop) / RATE
    central = (times >= note.start - 0.04) & (times <= note.start + 0.07)
    if not np.any(central):
        return {}
    idx = int(np.argmax(np.where(central, energy, 0)))
    peak = float(energy[idx])
    floor = float(np.median(energy[: max(1, min(idx, 8))]))
    if peak <= max(1e-6, 3 * floor):
        return {}
    result = {}
    for frac in (0.10, 0.20, 0.35):
        limit = max(peak * frac, 3 * floor)
        if limit >= peak:
            continue
        first = idx
        while first > 0 and energy[first - 1] >= limit:
            first -= 1
        if first == 0:
            continue
        result[f"attack{round(frac * 100)}"] = float(times[first])
    return result
