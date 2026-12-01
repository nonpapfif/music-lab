"""Prepare audio with the Music Copy seek and encoder settings."""

import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import imageio_ffmpeg

from .audio import file_hash, inspect_audio

Command = Callable[[list[str]], None]


class SourceChangedError(ValueError):
    """The input changed during preparation."""


def _execute(args: list[str]) -> None:
    subprocess.run(args, check=True)


def prepare_legacy_audio(
    original: Path,
    target: Path,
    *,
    start: float | None = None,
    end: float | None = None,
    execute: Command = _execute,
) -> dict[str, Any]:
    """Render byte-compatible legacy FLAC and return the existing source fields."""
    info = inspect_audio(original)
    original_hash = file_hash(original)
    duration = info["duration_seconds"]
    if start is not None and not 0 <= start < duration:
        raise ValueError("Crop start must be inside source duration")
    if end is not None and not (start or 0) < end <= duration + 0.1:
        raise ValueError("Crop end must be after start and inside source duration")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp.flac")
    args = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-y"]
    if start is not None:
        args += ["-ss", str(start)]
    args += ["-i", str(original)]
    if end is not None:
        args += ["-t", str(end - (start or 0))]
    args += [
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
        str(temporary),
    ]
    execute(args)
    audio = inspect_audio(temporary)
    audio.pop("format")
    audio.pop("frames")
    if file_hash(original) != original_hash:
        raise SourceChangedError("Source changed during preparation")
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
