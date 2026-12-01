"""Decode reference audio to the transcription sample rate."""

from __future__ import annotations

from pathlib import Path

from .features import RATE, Audio
from .pcm import _digest, decode_audio

__all__ = ["RATE", "Audio", "AudioStageError", "_digest", "decode"]


class AudioStageError(RuntimeError):
    def __init__(self, stage: str, path: Path, cause: Exception):
        super().__init__(f"{stage} failed for {path}: {cause}")
        self.stage = stage
        self.path = path


def decode(path: Path, *, side: bool = False) -> Audio:
    return decode_audio(path, side=side, stage_error=AudioStageError)
