"""Decode reference audio to the transcription sample rate."""

from __future__ import annotations

import subprocess
from pathlib import Path

from .features import RATE, Audio
from .pcm import _decode, _digest

__all__ = ["RATE", "Audio", "AudioStageError", "_digest", "decode"]


class AudioStageError(RuntimeError):
    def __init__(self, stage: str, path: Path, cause: Exception):
        super().__init__(f"{stage} failed for {path}: {cause}")
        self.stage = stage
        self.path = path


def decode(path: Path, *, side: bool = False) -> Audio:
    try:
        return _decode(path, side=side)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        raise AudioStageError("decode", path, exc) from exc
