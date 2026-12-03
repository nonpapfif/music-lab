"""Project TabCNN string-state probabilities onto existing guitar note cells."""

from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from stem_separation.runtime import assets_root

TUNING = (40, 45, 50, 55, 59, 64)
SAMPLE_RATE = 22050
HOP = 512
MODEL_SHA256 = "8d9ce59157bdab37fb4816d32d7f29f3da0cdbf3c7876707c819af4d1f88e6b7"


def string_scores(
    probabilities: NDArray[np.float32], notes: list[int], start: float, end: float
) -> dict[int, list[float]]:
    """Mean class probability per pitch and one-based string, never inferred pitches."""
    left = max(0, round(start * SAMPLE_RATE / HOP))
    right = min(len(probabilities), max(left + 1, round(end * SAMPLE_RATE / HOP) + 1))
    if left >= right:
        return {}
    scores = probabilities[left:right].mean(axis=0)
    return {
        n: [
            round(float(scores[6 - s, n - TUNING[6 - s] + 1]), 5)
            if 0 <= n - TUNING[6 - s] <= 19
            else 0.0
            for s in range(1, 7)
        ]
        for n in notes
    }


def project_scores(
    phrases: list[dict[str, Any]],
    timeline: list[dict[str, Any]],
    probabilities: NDArray[np.float32],
) -> None:
    """Keep evidence with its original grid and note identity."""
    for phrase in phrases:
        if not phrase.get("cells"):
            continue
        bar = timeline[phrase["bar"] - 1]
        starts = bar["cell_starts"]
        scores = [
            string_scores(probabilities, cell, start, end)
            for cell, start, end in zip(phrase["cells"], starts, [*starts[1:], bar["end"]])
        ]
        scores.extend({} for _ in range(len(phrase["cells"]) - len(scores)))
        phrase["guitar_string_evidence"] = {
            "model_sha256": MODEL_SHA256,
            "scores": [{str(n): p for n, p in score.items()} for score in scores],
        }


def add_string_evidence(
    path: Path, phrases: list[dict[str, Any]], timeline: list[dict[str, Any]]
) -> None:
    """Optional local guitar audio evidence for model-assisted Studio analysis."""
    model = assets_root() / "models/transcription/tabcnn-gpfx/tabcnn-gpfx.onnx"
    if (
        not model.is_file()
        or any(find_spec(name) is None for name in ("librosa", "onnxruntime", "mido"))
        or not any(any(p.get("cells") or []) for p in phrases)
    ):
        return
    # Match the existing TabCNN pilot's input decoding and frontend. Studio also
    # accepts ffmpeg-only formats; those retain the score-only fingering path.
    import soundfile as sf

    try:
        info = sf.info(path)
    except sf.LibsndfileError:
        # The existing TabCNN frontend accepts libsndfile formats only.
        return
    if info.duration < 0.25:
        return
    from musiccopy.transcription.transcribe_tabcnn import infer_frames

    waveform, rate = sf.read(path, dtype="float32", always_2d=True)
    frames, _, _ = infer_frames(waveform, rate, model)
    project_scores(phrases, timeline, np.exp(frames))
