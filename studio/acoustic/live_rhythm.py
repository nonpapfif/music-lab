"""Project locally estimated beat events onto the fixed-meter Studio clock."""

from typing import Any

import numpy as np

from .clock_features import RATE, Audio, _onsets
from .rhythm import downbeat_candidate

Grid = tuple[float, list[float], list[dict[str, float]], str, dict[str, Any]]


def has_activity(x: Audio) -> bool:
    """Reject silence and effectively constant levels before trusting whitened onset evidence."""
    block = round(0.25 * RATE)
    if len(x) < RATE * 3 or not np.isfinite(x).all() or np.max(abs(x)) < 1e-4:
        return False
    level = np.sqrt(np.mean(x[: len(x) // block * block].reshape(-1, block) ** 2, axis=1))
    return bool(np.quantile(level, 0.9) - np.quantile(level, 0.1) > 0.015 * np.median(level))


def from_events(x: Audio, beats: list[float], downbeats: list[float], meter: int) -> Grid | None:
    """Admit a coherent beat sequence, retaining local timing instead of a constant BPM."""
    if not has_activity(x):
        return None
    seconds = len(x) / RATE
    times = np.asarray(beats, dtype=np.float64)
    starts = np.asarray(downbeats, dtype=np.float64)
    if (
        times.ndim != 1
        or starts.ndim != 1
        or not np.isfinite(times).all()
        or not np.isfinite(starts).all()
        or np.any(np.diff(times) <= 0)
        or np.any(np.diff(starts) <= 0)
    ):
        return None
    times = times[(times >= 0) & (times < seconds)]
    if len(times) < max(8, 2 * meter):
        return None
    intervals = np.diff(times)
    spacing = float(np.median(intervals))
    tempo = 60 / spacing
    # Minimal peak decoding already requires positive beat logits. Reject sparse,
    # implausible clocks rather than converting a few isolated peaks to a tempo.
    # Respect the supported 4 BPM lower limit for each local interval,
    # not just the nominal tempo. This leaves headroom below the 24-bit
    # MIDI tempo ceiling even at the boundary of a long phrase break.
    if (
        not 55 <= tempo <= 300
        or np.any(intervals < 0.15)
        or np.any(intervals > 60 / 4)
        or np.mean((intervals >= 0.55 * spacing) & (intervals <= 1.65 * spacing)) < 0.85
        or times[-1] - times[0] < 0.75 * seconds
    ):
        return None
    votes = np.zeros(meter, dtype=int)
    for start in starts[(starts >= 0) & (starts < seconds)]:
        nearest = int(np.argmin(abs(times - start)))
        if abs(times[nearest] - start) <= 0.07:
            votes[nearest % meter] += 1
    total = int(votes.sum())
    if not total:
        return None
    phase = int(np.argmax(votes))
    agreement = float(votes[phase] / total)
    if total < 2 or agreement < 0.60:
        return None
    # Keep the existing first-activity test and confidence/uncertainty contract.
    # The model votes are agreement with the selected meter, not probabilities.
    downbeat = downbeat_candidate(x, _onsets(x), spacing, meter, None)
    downbeat.update(
        seconds=float(times[phase]),
        method="beat_this_downbeat_candidate",
        confidence=0.25,
        uncertain=True,
        candidates=[
            {"seconds": float(times[i]), "meter_votes": int(votes[i])} for i in range(meter)
        ],
        meter_agreement=round(agreement, 3),
        observed_pickup_beats=times[:phase].tolist(),
    )
    return tempo, times[phase:].tolist(), [], "beat-this", downbeat
