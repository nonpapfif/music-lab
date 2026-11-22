"""Decode reference audio and expose the shared separation strategies."""

from __future__ import annotations

import hashlib
import io
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from musiccopy.separation.demucs import (
    AudioStageError,
    DemucsSeparator,
    EvidenceTrack,
    MixReference,
    SeparationStrategy,
)
from scipy import signal

from musiccopy.runtime import ROOT
from musiccopy.separation import demucs

from .features import RATE, Audio

__all__ = [
    "RATE",
    "Audio",
    "AudioStageError",
    "DemucsSeparator",
    "EvidenceTrack",
    "MixReference",
    "SeparationStrategy",
    "archive",
    "decode",
    "select_strategy",
    "torch_home",
]


def torch_home() -> Path:
    return demucs.torch_home(ROOT / "models/torch")


def select_strategy(backend: str) -> SeparationStrategy:
    return demucs.select_strategy(backend, cache=ROOT / "models/torch")


def archive(path: Path, destination: Path) -> Path:
    if path.resolve() != destination.resolve():
        shutil.copyfile(path, destination)
    return destination


def decode(path: Path, *, side: bool = False) -> Audio:
    try:
        return _decode(path, side=side)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        raise AudioStageError("decode", path, exc) from exc


def _decode(path: Path, *, side: bool = False) -> Audio:
    try:
        raw, rate = sf.read(path, always_2d=True, dtype="float32")
    except sf.LibsndfileError:
        result = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(path),
                "-map",
                "0:a:0",
                *([] if side else ["-ac", "1"]),
                "-ar",
                str(RATE),
                "-c:a",
                "pcm_f32le",
                "-f",
                "wav" if side else "f32le",
                "-",
            ],
            capture_output=True,
            check=True,
        )
        if side:
            # Preserve the input stream's channel count in the WAV header. A
            # surround downmix could otherwise masquerade as a stereo source.
            raw, rate = sf.read(io.BytesIO(result.stdout), always_2d=True, dtype="float32")
        else:
            raw = np.frombuffer(result.stdout, dtype="<f4").reshape(-1, 1)
            rate = RATE
    if side:
        mono = (
            (raw[:, 0].astype(np.float64) - raw[:, -1]) * 0.5
            if raw.shape[1] == 2
            else np.zeros(len(raw))
        )
    else:
        mono = raw.mean(axis=1, dtype=np.float64)
    if not len(mono) or not np.isfinite(mono).all():
        raise ValueError(f"Empty or nonfinite audio in {path}")
    if rate != RATE:
        divisor = math.gcd(rate, RATE)
        mono = signal.resample_poly(mono, RATE // divisor, rate // divisor)
    return mono


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
