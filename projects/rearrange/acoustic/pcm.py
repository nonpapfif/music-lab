"""Decode and hash local PCM audio."""

import io
import math
import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from . import file_identity
from .features import RATE, Audio

_digest = file_identity.file_sha256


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


def decode_audio(
    path: Path,
    *,
    side: bool,
    stage_error: Callable[[str, Path, Exception], RuntimeError],
) -> Audio:
    try:
        return _decode(path, side=side)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        raise stage_error("decode", path, exc) from exc
