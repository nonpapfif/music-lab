"""Run the pinned Beat This checkpoint in an isolated CPU-only interpreter."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

MODEL_SHA256 = "8c328b45f59d8dd3dff219253ff6a8d6482be57d0133a29140e2febbf8eb8331"
MODEL_VERSION = "1.1.0"


def load_estimator(checkpoint: Path) -> Any:
    with checkpoint.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != MODEL_SHA256:
            raise ValueError("Unexpected Beat This final0 checkpoint hash")
    if version("beat-this") != MODEL_VERSION:
        raise ValueError(f"Beat This requires version {MODEL_VERSION}")
    import torch
    from beat_this.inference import Audio2Beats  # type: ignore[import-not-found]

    torch.set_num_threads(2)
    return Audio2Beats(str(checkpoint), device="cpu")


def predict(estimator: Any, source: Path) -> dict[str, Any]:
    data, rate = sf.read(source, dtype="float32", always_2d=True)
    if rate != 44100 or data.shape[1] != 2:
        raise ValueError("Expected 44.1 kHz stereo prepared audio")
    x = resample_poly(data.mean(axis=1, dtype=np.float64), 1, 2)
    beats, downbeats = estimator(x, 22050)
    return {
        "raw_beats": beats.tolist(),
        "raw_downbeats": downbeats.tolist(),
        "model_sha256": MODEL_SHA256,
        "model_version": MODEL_VERSION,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    print(json.dumps(predict(load_estimator(args.checkpoint), args.source), allow_nan=False))


if __name__ == "__main__":
    main()
