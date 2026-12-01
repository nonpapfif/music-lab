"""Decode reference audio and expose the shared separation strategies."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from musiccopy.separation.demucs import (
    AudioStageError,
    DemucsSeparator,
    EvidenceTrack,
    MixReference,
    SeparationStrategy,
)

from musiccopy.runtime import ROOT
from musiccopy.separation import demucs

from .features import RATE, Audio
from .pcm import _decode, _digest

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
