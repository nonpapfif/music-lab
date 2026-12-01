"""Demucs backends and the mix-only fallback used by Studio."""

import importlib.util
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .runtime import ROOT, assets_root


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
    def __init__(self, model: str = "htdemucs", cache: Path | None = None):
        self.model = model
        self.cache = cache

    def extract(self, mix: Path, folder: Path) -> list[EvidenceTrack]:
        try:
            paths = _separate(mix, folder / "separated", self.model, self.cache)
        except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
            raise AudioStageError("separation", mix, exc) from exc
        return [
            EvidenceTrack(name, path, f"demucs_{self.model}_estimate")
            for name, path in paths.items()
        ]


def torch_home(default: Path | None = None) -> Path:
    root = ROOT if __package__ == "musiccopy.separation" else assets_root()
    return Path(os.environ.get("TORCH_HOME", str(default or root / "models/torch")))


def select_strategy(backend: str, cache: Path | None = None) -> SeparationStrategy:
    if backend == "demucs-6s":
        return DemucsSeparator("htdemucs_6s", cache)
    if backend == "auto" and importlib.util.find_spec("demucs"):
        if (torch_home(cache) / "hub/checkpoints/5c90dfd2-34c22ccb.th").is_file():
            return DemucsSeparator("htdemucs_6s", cache)
        return DemucsSeparator(cache=cache)
    if backend == "demucs":
        return DemucsSeparator(cache=cache)
    return MixReference()


def _separate(path: Path, output: Path, model: str, cache: Path | None) -> dict[str, Path]:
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
            "TORCH_HOME": str(torch_home(cache)),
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
