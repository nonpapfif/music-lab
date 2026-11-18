"""Public entry point for local audio analysis."""

from pathlib import Path
from typing import Any

from acoustic.analyzer import AudioAnalyzer


def analyze_audio(
    path: Path,
    output: Path,
    *,
    bpm: float | None = None,
    beats_per_bar: int = 4,
    stems: dict[str, Path] | None = None,
    backend: str = "auto",
    first_downbeat: float | None = None,
) -> dict[str, Any]:
    return AudioAnalyzer().analyze(
        path,
        output,
        bpm=bpm,
        beats_per_bar=beats_per_bar,
        stems=stems,
        backend=backend,
        first_downbeat=first_downbeat,
    )
