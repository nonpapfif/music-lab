"""Inspect audio and prepare the Music Copy source FLAC."""

import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .file_identity import file_sha256 as file_hash

Command = Callable[[list[str]], None]


class SourceChangedError(ValueError):
    """The input changed during preparation."""


def _execute(args: list[str]) -> None:
    subprocess.run(args, check=True)


def ffmpeg_executable() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def inspect_audio(path: Path) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf

    info = sf.info(path)
    peak = 0.0
    power = 0.0
    samples = 0
    for block in sf.blocks(path, blocksize=441000, always_2d=True):
        if not np.isfinite(block).all():
            raise ValueError("Audio contains non-finite samples")
        peak = max(peak, float(np.abs(block).max()))
        power += float(np.sum(block * block))
        samples += block.size
    if not samples or samples != info.frames * info.channels or peak <= 1e-7:
        raise ValueError("Audio is empty, truncated, or silent")
    return {
        "path": str(path),
        "duration_seconds": info.duration,
        "sample_rate": info.samplerate,
        "channels": info.channels,
        "frames": info.frames,
        "format": info.format,
        "peak": peak,
        "rms": (power / max(1, samples)) ** 0.5,
    }


def is_youtube_url(url: str) -> bool:
    return (
        re.fullmatch(r"https://(?:www\.)?(?:youtube\.com/watch\?[^\s]+|youtu\.be/[^\s]+)", url)
        is not None
    )


def youtube_download_command(url: str, folder: Path, ffmpeg: str) -> list[str]:
    return [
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
        str(folder / "download.%(ext)s"),
        "--",
        url,
    ]


def validate_crop(start: float | None, end: float | None, duration: float) -> None:
    if start is not None and not 0 <= start < duration:
        raise ValueError("Crop start must be inside source duration")
    if end is not None and not (start or 0) < end <= duration + 0.1:
        raise ValueError("Crop end must be after start and inside source duration")


def reference_flac_command(
    ffmpeg: str,
    source: Path | str,
    target: Path,
    start: float | None,
    duration: float | None,
    *,
    first_stream: bool = False,
) -> list[str]:
    args = [ffmpeg, "-nostdin", "-v", "error", "-y"]
    if start is not None:
        args += ["-ss", f"{start:.9f}"]
    args += ["-i", str(source)]
    if duration is not None:
        args += ["-t", f"{duration:.9f}"]
    if first_stream:
        args += ["-map", "0:a:0"]
    return args + [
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


def prepare_legacy_audio(
    original: Path | str,
    target: Path,
    *,
    start: float | None = None,
    end: float | None = None,
    execute: Command = _execute,
    ffmpeg: Callable[[], str] = ffmpeg_executable,
    temporary: Path | None = None,
    create_parent: bool = True,
    source_changed_error: type[Exception] = SourceChangedError,
) -> dict[str, Any]:
    """Render byte-compatible legacy FLAC and return the existing source fields."""
    source = Path(original)
    info = inspect_audio(source)
    original_hash = file_hash(source)
    duration = info["duration_seconds"]
    validate_crop(start, end, duration)
    if create_parent:
        target.parent.mkdir(parents=True, exist_ok=True)
    if temporary is None:
        temporary = target.with_suffix(".tmp.flac")
    execute(
        reference_flac_command(
            ffmpeg(), original, temporary, start, end - (start or 0) if end is not None else None
        )
    )
    audio = inspect_audio(temporary)
    audio.pop("format")
    audio.pop("frames")
    if file_hash(source) != original_hash:
        raise source_changed_error("Source changed during preparation")
    prepared_hash = file_hash(temporary)
    temporary.replace(target)
    return {
        "file": str(target),
        "original_file": str(original),
        "start_seconds": start or 0,
        "end_seconds": end or duration,
        "gain_db": -4,
        "original_sha256": original_hash,
        "sha256": prepared_hash,
        "audio": {**audio, "path": str(target)},
    }
