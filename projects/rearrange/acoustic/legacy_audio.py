"""Inspect audio and prepare the Music Copy source FLAC."""

import hashlib
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

Command = Callable[[list[str]], None]


class SourceChangedError(ValueError):
    """The input changed during preparation."""


def _execute(args: list[str]) -> None:
    subprocess.run(args, check=True)


def ffmpeg_executable() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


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
    if start is not None and not 0 <= start < duration:
        raise ValueError("Crop start must be inside source duration")
    if end is not None and not (start or 0) < end <= duration + 0.1:
        raise ValueError("Crop end must be after start and inside source duration")
    if create_parent:
        target.parent.mkdir(parents=True, exist_ok=True)
    if temporary is None:
        temporary = target.with_suffix(".tmp.flac")
    args = [ffmpeg(), "-nostdin", "-v", "error", "-y"]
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
