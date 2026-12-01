"""Inspect and prepare reference audio without changing the original."""

import math
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import imageio_ffmpeg
import numpy as np
import soundfile as sf
from scipy import signal

from acoustic.clock_features import RATE, Audio
from acoustic.legacy_audio import (
    file_hash,
    inspect_audio,
    is_youtube_url,
    reference_flac_command,
    validate_crop,
    youtube_download_command,
)


def decode_reference(path: Path) -> Audio:
    raw, rate = sf.read(path, always_2d=True, dtype="float32")
    mono = raw.mean(axis=1, dtype=np.float64)
    if rate == RATE:
        return mono
    divisor = math.gcd(rate, RATE)
    return signal.resample_poly(mono, RATE // divisor, rate // divisor)


def download_youtube(url: str, output: Path) -> Path:
    if not is_youtube_url(url):
        raise ValueError("Only YouTube watch and short URLs are supported")
    subprocess.run(
        youtube_download_command(url, output, imageio_ffmpeg.get_ffmpeg_exe()),
        check=True,
        stdout=subprocess.DEVNULL,
    )
    return output / "download.wav"


def render_reference(
    original: Path, target: Path, start: float | None, end: float | None
) -> tuple[str, float, float, dict[str, Any]]:
    original_hash = file_hash(original)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    with TemporaryDirectory(prefix=".decode-", dir=target.parent) as directory:
        decoded = original
        try:
            info = inspect_audio(decoded)
        except sf.LibsndfileError:
            # Decode containers unsupported by libsndfile before sample-based trimming.
            decoded = Path(directory) / "decoded.wav"
            subprocess.run(
                [
                    ffmpeg,
                    "-nostdin",
                    "-v",
                    "error",
                    "-i",
                    str(original),
                    "-map",
                    "0:a:0",
                    "-c:a",
                    "pcm_f32le",
                    str(decoded),
                ],
                check=True,
            )
            info = inspect_audio(decoded)
        duration = info["duration_seconds"]
        validate_crop(start, end, duration)

        rate = info["sample_rate"]
        offset = round((start or 0) * rate) / rate
        limit = duration if end is None else round(min(end, duration) * rate) / rate
        if offset >= limit:
            raise ValueError("Crop does not contain any source audio samples")
        command = reference_flac_command(
            ffmpeg,
            decoded,
            target,
            offset if start is not None else None,
            limit - offset if end is not None else None,
            first_stream=True,
        )
        subprocess.run(command, check=True)
    audio = inspect_audio(target)
    if file_hash(original) != original_hash:
        raise ValueError("Source changed during preparation")
    return original_hash, duration, offset, audio
