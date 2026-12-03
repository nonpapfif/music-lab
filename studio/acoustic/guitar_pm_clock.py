"""Independent pick-attack timing evidence for conservative palm-mute cues."""

from typing import Any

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


# Selected prospectively on IDMT AR, Guitar-TECHS P1 and AG-PT tuning players.
PALM_POLICY: dict[str, Any] = {
    "initial": 0.25,
    "periodicity": 0.85,
    "continuity": 0.4,
    "range": 0.3,
    "crest": 6.0,
    "preceding_energy": -5.0,
    "decay_80": 3.0,
    "decay_160": 10.0,
    "grid_delta": 0.05,
    "anchor": "attack35",
    "anchor_delta": 0.03,
}


STRICT_PALM_POLICY: dict[str, Any] = {
    **PALM_POLICY,
    "initial": 0.35,
    "range": 0.5,
    "decay_160": 13.0,
    "grid_delta": 0.01,
    "anchor_delta": 0.02,
}
STRICT_PALM_ENABLED = True


def refined_physical(f: dict[str, float], strict: bool = False) -> bool:
    p = STRICT_PALM_POLICY if strict else PALM_POLICY
    return (
        abs(f["initial"]) <= p["initial"]
        and f["periodicity"] >= p["periodicity"]
        and f["continuity"] >= p["continuity"]
        and f["range"] <= p["range"]
        and f["crest"] >= p["crest"]
        and f["preceding_energy"] <= p["preceding_energy"]
        and f["decay_80"] >= p["decay_80"]
        and f["decay_160"] >= p["decay_160"]
    )


def clock_pass(raw_start: float, grid_start: float, attack: float, strict: bool = False) -> bool:
    p = STRICT_PALM_POLICY if strict else PALM_POLICY
    return (
        abs(raw_start - grid_start) <= p["grid_delta"]
        and abs(attack - grid_start) <= p["anchor_delta"]
    )
