"""Inspect and prepare reference audio without changing the original."""

import math
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import imageio_ffmpeg
import numpy as np
import soundfile as sf
from scipy import signal

from .features import RATE, Audio
from .legacy_audio import file_hash, inspect_audio


def decode_reference(path: Path) -> Audio:
    raw, rate = sf.read(path, always_2d=True, dtype="float32")
    mono = raw.mean(axis=1, dtype=np.float64)
    if rate == RATE:
        return mono
    divisor = math.gcd(rate, RATE)
    return signal.resample_poly(mono, RATE // divisor, rate // divisor)


def download_youtube(url: str, output: Path) -> Path:
    if not re.fullmatch(r"https://(?:www\.)?(?:youtube\.com/watch\?[^\s]+|youtu\.be/[^\s]+)", url):
        raise ValueError("Only YouTube watch and short URLs are supported")
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [
            sys.executable,
            "-m",
            "yt_dlp",
            "--no-playlist",
            "--extract-audio",
            "--audio-format",
            "wav",
            "--ffmpeg-location",
            ffmpeg,
            "--output",
            str(output / "download.%(ext)s"),
            "--",
            url,
        ],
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
        if start is not None and not 0 <= start < duration:
            raise ValueError("Crop start must be inside source duration")
        if end is not None and not (start or 0) < end <= duration + 0.1:
            raise ValueError("Crop end must be after start and inside source duration")

        rate = info["sample_rate"]
        offset = round((start or 0) * rate) / rate
        limit = duration if end is None else round(min(end, duration) * rate) / rate
        if offset >= limit:
            raise ValueError("Crop does not contain any source audio samples")
        command = [ffmpeg, "-nostdin", "-v", "error", "-y"]
        if start is not None:
            command += ["-ss", str(offset)]
        command += ["-i", str(decoded)]
        if end is not None:
            command += ["-t", str(limit - offset)]
        command += [
            "-map",
            "0:a:0",
            "-af",
            "volume=-4dB",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-c:a",
            "flac",
            "-sample_fmt",
            "s32",
            str(target),
        ]
        subprocess.run(command, check=True)
    audio = inspect_audio(target)
    if file_hash(original) != original_hash:
        raise ValueError("Source changed during preparation")
    return original_hash, duration, offset, audio
