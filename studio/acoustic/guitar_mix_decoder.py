"""Decode guitar notes from an aligned separated mixture estimate."""

from __future__ import annotations

import itertools

import numpy as np
from scipy import signal

from .features import RATE, Audio
from .note_model import NoteSpan


def decode_guitar_mix(
    activity: Audio, attacks: Audio, sample_count: int, step: float
) -> list[NoteSpan]:
    # Frozen on separated guitar tuning data, not isolated stems.
    frame_threshold = 0.38
    onset_threshold = 0.70
    minimum_frames = 4
    gap_frames = 2
    spans: list[NoteSpan] = []
    duration = sample_count / RATE
    for index in range(activity.shape[1]):
        values = activity[:, index]
        peaks = signal.find_peaks(
            attacks[:, index], height=onset_threshold, distance=4, prominence=0.12
        )[0]
        peaks = [
            p
            for p in peaks
            if np.max(values[max(0, p - 2) : min(len(values), p + 7)]) >= frame_threshold
        ]
        used = np.zeros(len(values), dtype=bool)
        for start, ceiling in itertools.pairwise([*peaks, len(values)]):
            stop = start
            below = 0
            while stop < ceiling and below < gap_frames:
                below = below + 1 if values[stop] < frame_threshold else 0
                stop += 1
            if stop - below - start < minimum_frames:
                # The acoustic attack may precede the frame posterior.
                future = np.flatnonzero(values[start : min(ceiling, start + 7)] >= frame_threshold)
                if not len(future):
                    continue
                stop = start + int(future[0])
                below = 0
                while stop < ceiling and below < gap_frames:
                    below = below + 1 if values[stop] < frame_threshold else 0
                    stop += 1
            end = stop - below
            if end - start < minimum_frames:
                continue
            used[start:end] = True
            spans.append(
                NoteSpan(
                    index + 21,
                    start * step,
                    min(duration, end * step),
                    round(float(np.mean(values[start:end])), 3),
                )
            )
        # Recover strong legato activity without duplicating an onset-led note.
        remaining = (values >= frame_threshold) & ~used
        edges = np.flatnonzero(np.diff(np.r_[False, remaining, False]))
        for begin, end in edges.reshape(-1, 2):
            if end - begin < minimum_frames or (
                (begin > 0 and used[begin - 1]) or (end < len(used) and used[end])
            ):
                continue
            strength = float(np.mean(values[begin:end]))
            if strength >= 0.5:
                spans.append(
                    NoteSpan(
                        index + 21, begin * step, min(duration, end * step), round(strength, 3)
                    )
                )
    # Re-anchor each candidate to the strongest nearby pitch-specific attack.
    # Never move a note across the preceding same-pitch release.
    anchored: list[NoteSpan] = []
    last_end: dict[int, float] = {}
    for note in sorted(spans, key=lambda n: n.start):
        index = note.pitch - 21
        frame = round(note.start / step)
        left, right = max(0, frame - 7), min(len(attacks), frame + 8)
        peak = left + int(np.argmax(attacks[left:right, index]))
        onset = peak * step
        if attacks[peak, index] >= 0.30 and onset < note.end - step:
            onset = max(onset, last_end.get(note.pitch, 0.0))
            if onset < note.end:
                note = NoteSpan(note.pitch, onset, note.end, note.score)
        anchored.append(note)
        last_end[note.pitch] = note.end
    return sorted(anchored, key=lambda n: n.start)
