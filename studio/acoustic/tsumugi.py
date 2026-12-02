"""Read aligned bass note candidates from Music Copy's isolated local worker."""

import json
import math
import os
import subprocess
from pathlib import Path

from musiccopy.runtime import legacy_python
from stem_separation.runtime import ROOT, assets_root

from .note_model import NoteSpan


def validate_bass_assets() -> tuple[Path, Path]:
    python = legacy_python()
    if not python.is_file() or not os.access(python, os.X_OK):
        raise FileNotFoundError(
            f"Tsumugi requires an executable Music Copy interpreter at {python}; set MCOPY_PYTHON"
        )
    assets = assets_root()
    if not (assets / "models/transcription/bass_v2.pth").is_file():
        raise FileNotFoundError("Tsumugi bass checkpoint is missing under MCOPY_ASSETS_ROOT")
    if not (assets / "vendor/tsumugi").is_dir():
        raise FileNotFoundError("Tsumugi vendor code is missing under MCOPY_ASSETS_ROOT")
    return python, assets


def transcribe_bass(source: Path, output: Path, duration: float) -> list[NoteSpan]:
    python, assets = validate_bass_assets()
    env = {**os.environ, "MCOPY_ASSETS_ROOT": str(assets)}
    for key in ("OPENAI_API_KEY", "GEMINI_API_KEY", "MVSEP_API_TOKEN"):
        env.pop(key, None)
    result = subprocess.run(
        [
            str(python),
            "-m",
            "musiccopy.transcription.audio_worker",
            "transcribe",
            "--input",
            str(source.resolve()),
            "--output",
            str(output.resolve()),
            "--part",
            "bass",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        detail = result.stderr.strip().splitlines()
        raise RuntimeError(
            f"Tsumugi bass worker exited {result.returncode}: {detail[-1] if detail else 'no error text'}"
        )
    data = json.loads(output.read_text())
    if data.get("status") != "machine_candidates" or not isinstance(data.get("notes"), list):
        raise ValueError("Invalid Tsumugi bass candidate document")
    spans = []
    for note in data["notes"]:
        pitch, start, end = note["pitch"], note["start_seconds"], note["end_seconds"]
        if (
            type(pitch) is not int
            or not 0 <= pitch <= 127
            or any(type(t) not in (int, float) or not math.isfinite(t) for t in (start, end))
            or not 0 <= start <= end
        ):
            raise ValueError("Invalid Tsumugi bass note")
        if start == end:
            continue
        if start < duration:
            # The worker has no confidence field. This is a fixed, uncalibrated weight.
            spans.append(NoteSpan(pitch, start, min(end, duration), 0.5))
    return spans
