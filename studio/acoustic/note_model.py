"""CPU inference and a local note decoder for Spotify's ICASSP Basic Pitch model."""

from __future__ import annotations

import importlib
import itertools
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from scipy import signal

from stem_separation.runtime import assets_root

from .features import RATE, Audio
from .file_identity import file_sha256 as _digest

MODEL = assets_root() / "models/basic-pitch/nmp.onnx"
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
    synth_pitch_ranker = False
    synth_pitch_combined = False

    def __init__(
        self,
        path: Path = MODEL,
        *,
        stage_error: Callable[[str, Path, Exception], RuntimeError] | None = None,
        synth_pitch_ranker: bool = False,
        synth_pitch_combined: bool = False,
    ):
        if _digest(path) != SHA256:
            raise ValueError(f"Basic Pitch checkpoint checksum mismatch: {path}")
        if synth_pitch_ranker and synth_pitch_combined:
            raise ValueError("Choose one synth pitch decoder")
        self.path = path
        self.synth_pitch_ranker = synth_pitch_ranker
        self.synth_pitch_combined = synth_pitch_combined
        try:
            ort = importlib.import_module("onnxruntime")
        except ImportError as exc:
            if stage_error is None:
                from .media import AudioStageError

                stage_error = AudioStageError
            raise stage_error("transcription runtime", path, exc) from exc
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    def predict(self, x: Audio, *, family: str | None = None) -> list[NoteSpan]:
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
        # Instrument settings were selected before scoring held-out examples.
        if family == "guitar":
            frame_threshold, onset_threshold, minimum_frames = 0.47, 0.70, 7
        elif family == "synth":
            frame_threshold, onset_threshold, minimum_frames = 0.20, 0.70, 10
        else:
            frame_threshold, onset_threshold, minimum_frames = 0.29, 0.52, 7
        for k in range(activity.shape[1]):
            mask = activity[:, k] >= frame_threshold
            edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
            attack_peaks = signal.find_peaks(
                attacks[:, k], height=onset_threshold, distance=7, prominence=0.16
            )[0]
            for a, b in edges.reshape(-1, 2):
                cuts = [a, *attack_peaks[(attack_peaks > a + 6) & (attack_peaks < b - 6)], b]
                for begin, end in itertools.pairwise(cuts):
                    if end - begin < minimum_frames:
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
        spans.sort(key=lambda n: n.start)
        if family == "synth" and spans:
            from .note_release import refine_synth_releases

            released = refine_synth_releases(x, spans, activity, attacks, sample_step / RATE)
            if self.synth_pitch_ranker:
                from .synth_pitch import refine_synth_pitches

                return refine_synth_pitches(x, released)
            if self.synth_pitch_combined:
                from .general_synth_pitch import refine_general_synth_pitches

                return refine_general_synth_pitches(
                    x, released, activity, attacks, sample_step / RATE
                )
            return released
        return spans
