"""CPU inference and a local note decoder for Spotify's ICASSP Basic Pitch model."""

from __future__ import annotations

import importlib
import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from scipy import signal

from .features import RATE, Audio
from .media import AudioStageError, _digest

MODEL = Path(__file__).resolve().parents[1] / "models/basic-pitch/nmp.onnx"
SHA256 = "2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec"
HOP = 256
WINDOW = 43844
MARGIN = 15
OUTPUT_FRAMES = 172


@dataclass(frozen=True)
class NoteSpan:
    pitch: int
    start: float
    end: float
    score: float


class NoteModel(Protocol):
    def predict(self, x: Audio) -> list[NoteSpan]: ...


class BasicPitch:
    def __init__(self, path: Path = MODEL):
        if _digest(path) != SHA256:
            raise ValueError(f"Basic Pitch checkpoint checksum mismatch: {path}")
        self.path = path
        try:
            ort = importlib.import_module("onnxruntime")
        except ImportError as exc:
            raise AudioStageError("transcription runtime", path, exc) from exc
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    def predict(self, x: Audio) -> list[NoteSpan]:
        # Align each block independently to original sample time to avoid clock drift.
        advance = WINDOW - 2 * MARGIN * HOP
        padded = np.pad(x.astype(np.float32), (MARGIN * HOP, WINDOW))
        notes = []
        onsets = []
        for i in range(0, len(x), advance):
            frame = padded[i : i + WINDOW].reshape(1, WINDOW, 1)
            note, onset = self.session.run(
                ["StatefulPartitionedCall:1", "StatefulPartitionedCall:2"],
                {"serving_default_input_2:0": frame},
            )
            notes.append(note[0, MARGIN:-MARGIN])
            onsets.append(onset[0, MARGIN:-MARGIN])
        sample_step = advance / (OUTPUT_FRAMES - 2 * MARGIN)
        count = int(np.ceil(len(x) / sample_step))
        activity = np.concatenate(notes)[:count]
        attacks = np.concatenate(onsets)[:count]
        spans: list[NoteSpan] = []
        for k in range(activity.shape[1]):
            mask = activity[:, k] >= 0.29
            edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
            attack_peaks = signal.find_peaks(
                attacks[:, k], height=0.52, distance=7, prominence=0.16
            )[0]
            for a, b in edges.reshape(-1, 2):
                cuts = [a, *attack_peaks[(attack_peaks > a + 6) & (attack_peaks < b - 6)], b]
                for begin, end in itertools.pairwise(cuts):
                    if end - begin < 7:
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
                            begin * sample_step / RATE,
                            min(len(x), end * sample_step) / RATE,
                            round(score, 3),
                        )
                    )
        return sorted(spans, key=lambda n: n.start)


class NoteCursor:
    """Query monotonically increasing source cells without scanning all previous events."""

    def __init__(self, spans: list[NoteSpan]):
        self.spans = spans
        self.index = 0
        self.active: list[NoteSpan] = []

    def cell(self, start: float, end: float) -> list[NoteSpan]:
        while self.index < len(self.spans) and self.spans[self.index].start < end:
            self.active.append(self.spans[self.index])
            self.index += 1
        self.active = [note for note in self.active if note.end > start]
        selected = [
            n for n in self.active if min(end, n.end) - max(start, n.start) >= 0.30 * (end - start)
        ]
        return sorted(selected, key=lambda n: -n.score)
