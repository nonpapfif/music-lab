"""Decode reference audio and acquire source tracks through a separation strategy."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import math
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]
from scipy import signal

from .features import RATE, Audio


class AudioStageError(RuntimeError):
    def __init__(self, stage: str, path: Path, cause: Exception):
        super().__init__(f"{stage} failed for {path}: {cause}")
        self.stage = stage
        self.path = path


@dataclass(frozen=True)
class EvidenceTrack:
    name: str
    path: Path
    origin: str


class SeparationStrategy(Protocol):
    def extract(self, mix: Path, folder: Path) -> list[EvidenceTrack]: ...


class MixReference:
    def extract(self, mix: Path, folder: Path) -> list[EvidenceTrack]:
        return [EvidenceTrack("mix", mix, "unseparated_mix")]


class DemucsSeparator:
    def __init__(self, model: str = "htdemucs"):
        self.model = model

    def extract(self, mix: Path, folder: Path) -> list[EvidenceTrack]:
        try:
            paths = _separate(mix, folder / "separated", self.model)
        except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
            raise AudioStageError("separation", mix, exc) from exc
        return [
            EvidenceTrack(name, path, f"demucs_{self.model}_estimate")
            for name, path in paths.items()
        ]


def torch_home() -> Path:
    return Path(
        os.environ.get("TORCH_HOME", str(Path(__file__).resolve().parents[1] / "models/torch"))
    )


def select_strategy(backend: str) -> SeparationStrategy:
    if backend == "demucs-6s":
        return DemucsSeparator("htdemucs_6s")
    if backend == "auto" and importlib.util.find_spec("demucs"):
        if (torch_home() / "hub/checkpoints/5c90dfd2-34c22ccb.th").is_file():
            return DemucsSeparator("htdemucs_6s")
        return DemucsSeparator()
    if backend == "demucs":
        return DemucsSeparator()
    return MixReference()


def archive(path: Path, destination: Path) -> Path:
    if path.resolve() != destination.resolve():
        shutil.copyfile(path, destination)
    return destination


def decode(path: Path, *, side: bool = False) -> Audio:
    try:
        return _decode(path, side=side)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        raise AudioStageError("decode", path, exc) from exc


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


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _separate(path: Path, output: Path, model: str) -> dict[str, Path]:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "demucs",
            "-n",
            model,
            "-d",
            "cpu",
            "--shifts",
            "0",
            "-o",
            str(output),
            str(path),
        ],
        check=True,
        stdout=sys.stderr,
        env={
            **os.environ,
            "TORCH_HOME": str(torch_home()),
        },
    )
    folder = output / model / path.stem
    names = ["bass", "drums", "vocals", "other"]
    if model == "htdemucs_6s":
        names.extend(["guitar", "piano"])
    paths = {name: folder / f"{name}.wav" for name in names}
    if not all(p.is_file() for p in paths.values()):
        raise RuntimeError("Demucs did not produce its expected stems")
    return paths
