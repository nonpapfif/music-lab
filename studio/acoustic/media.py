"""Decode reference audio and expose the shared separation strategies."""

from __future__ import annotations

import shutil
from pathlib import Path

from stem_separation.demucs import (
    AudioStageError,
    DemucsSeparator,
    EvidenceTrack,
    MixReference,
    SeparationStrategy,
    select_strategy,
    torch_home,
)

from .features import RATE, Audio
from .pcm import _digest, decode_audio

__all__ = [
    "RATE",
    "Audio",
    "AudioStageError",
    "DemucsSeparator",
    "EvidenceTrack",
    "MixReference",
    "SeparationStrategy",
    "_digest",
    "archive",
    "decode",
    "select_strategy",
    "torch_home",
]


def archive(path: Path, destination: Path) -> Path:
    if path.resolve() != destination.resolve():
        shutil.copyfile(path, destination)
    return destination


def decode(path: Path, *, side: bool = False) -> Audio:
    return decode_audio(path, side=side, stage_error=AudioStageError)
