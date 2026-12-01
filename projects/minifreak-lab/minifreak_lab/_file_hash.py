"""Hash files used by the MiniFreak matcher."""

from pathlib import Path

from .presets import digest


def sha(path: Path) -> str:
    return digest(path.read_bytes())
