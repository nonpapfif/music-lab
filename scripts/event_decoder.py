from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.signal import find_peaks

from scripts.note_model import NoteRows
from scripts.research_model import HOP, LOW, PITCHES, SR


def decode_events(
    probability: NDArray[np.float32],
    duration: float,
    frame_threshold: float = 0.5,
    onset_threshold: float = 0.6,
    edge_threshold: float | None = None,
) -> NoteRows:
    if probability.ndim != 3 or probability.shape[:2] != (3, PITCHES):
        raise ValueError("Expected frame, onset and offset probabilities")
    if not np.isfinite(probability).all() or not np.isfinite(duration) or duration <= 0:
        raise ValueError("Probabilities and duration must be finite and valid")
    if not 0 < frame_threshold < 1 or not 0 < onset_threshold < 1:
        raise ValueError("Decoder thresholds must lie strictly between zero and one")
    if edge_threshold is not None and not 0 < edge_threshold < 1:
        raise ValueError("Edge threshold must lie strictly between zero and one")
    result = []
    frame_count = probability.shape[-1]
    for pitch in range(PITCHES):
        frame, onset, offset = probability[:, pitch]
        active = frame >= frame_threshold
        attacks = find_peaks(np.pad(onset, (1, 1)), height=onset_threshold)[0] - 1
        starts = [int(t) for t in attacks if active[max(0, t - 1) : min(frame_count, t + 3)].any()]
        if edge_threshold is not None:
            rises = np.flatnonzero(np.diff(np.pad(active.astype(int), (1, 0))) == 1)
            starts.extend(
                int(t)
                for t in rises
                if not any(abs(t - s) <= 2 for s in starts)
                and onset[max(0, t - 2) : min(frame_count, t + 3)].max() >= edge_threshold
            )
            starts.sort()
        if frame_count and active[0] and not any(t <= 2 for t in starts):
            starts.insert(0, 0)
        releases = find_peaks(np.pad(offset, (1, 1)), height=0.6)[0] - 1
        ended = ~active & np.append(~active[1:], True)
        ended[releases] = True
        stops = np.flatnonzero(ended)
        for index, begin in enumerate(starts):
            limit = starts[index + 1] if index + 1 < len(starts) else frame_count
            position = int(np.searchsorted(stops, begin + 1))
            end = min(limit, int(stops[position])) if position < len(stops) else limit
            left, right = begin * HOP / SR, min(end * HOP / SR, duration)
            if right > left:
                result.append(
                    {
                        "start_seconds": left,
                        "end_seconds": right,
                        "midi_pitch": LOW + pitch,
                        "kind": "performed",
                    }
                )
    return sorted(result, key=lambda note: (note["start_seconds"], note["midi_pitch"]))
