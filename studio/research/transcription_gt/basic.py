"""Capture the production Basic Pitch activations and sweep its decoder thresholds."""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal

from acoustic.features import RATE, Audio
from acoustic.media import decode
from acoustic.note_model import HOP, MARGIN, OUTPUT_FRAMES, WINDOW, BasicPitch, NoteSpan

SAMPLE_STEP = (WINDOW - 2 * MARGIN * HOP) / (OUTPUT_FRAMES - 2 * MARGIN)


@dataclass(frozen=True)
class Settings:
    frame: float = 0.29
    onset: float = 0.52
    minimum: int = 7

    @property
    def name(self) -> str:
        return f"frame={self.frame},onset={self.onset},min={self.minimum}"


DEFAULT = Settings()


def grid() -> Iterator[Settings]:
    yield DEFAULT
    for frame, onset, minimum in itertools.product(
        (0.20, 0.29, 0.38, 0.47), (0.35, 0.52, 0.70), (4, 7, 10)
    ):
        settings = Settings(frame, onset, minimum)
        if settings != DEFAULT:
            yield settings


def decode_frames(
    activity: Audio, attacks: Audio, sample_count: int, settings: Settings
) -> list[NoteSpan]:
    spans = []
    for k in range(activity.shape[1]):
        mask = activity[:, k] >= settings.frame
        edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        attack_peaks = signal.find_peaks(
            attacks[:, k], height=settings.onset, distance=7, prominence=0.16
        )[0]
        for a, b in edges.reshape(-1, 2):
            cuts = [a, *attack_peaks[(attack_peaks > a + 6) & (attack_peaks < b - 6)], b]
            for begin, end in itertools.pairwise(cuts):
                if end - begin < settings.minimum:
                    continue
                score = float(np.mean(activity[begin:end, k]))
                if (
                    np.max(attacks[max(0, begin - 4) : min(len(attacks), begin + 6), k]) < 0.30
                    and score < 0.5
                ):
                    continue
                spans.append(
                    NoteSpan(
                        k + 21,
                        begin * SAMPLE_STEP / RATE,
                        min(sample_count, end * SAMPLE_STEP) / RATE,
                        round(score, 3),
                    )
                )
    return sorted(spans, key=lambda n: n.start)


def activations(model: BasicPitch, source: Path) -> tuple[Audio, Audio, int, list[NoteSpan]]:
    # Tap the exact production inference calls, not a third-party Basic Pitch decoder.
    class Capture:
        def __init__(self, session: Any):
            self.session = session
            self.notes: list[Audio] = []
            self.onsets: list[Audio] = []

        def run(self, outputs: Any, inputs: Any) -> Any:
            note, onset = self.session.run(outputs, inputs)
            self.notes.append(note[0, MARGIN:-MARGIN])
            self.onsets.append(onset[0, MARGIN:-MARGIN])
            return note, onset

    capture = Capture(model.session)
    session = model.session
    model.session = capture
    waveform = decode(source)
    try:
        baseline = model.predict(waveform)
    finally:
        model.session = session
    count = int(np.ceil(len(waveform) / SAMPLE_STEP))
    activity = np.concatenate(capture.notes)[:count]
    attacks = np.concatenate(capture.onsets)[:count]
    if decode_frames(activity, attacks, len(waveform), DEFAULT) != baseline:
        raise AssertionError("Sweep decoder does not reproduce the production default")
    return activity, attacks, len(waveform), baseline
