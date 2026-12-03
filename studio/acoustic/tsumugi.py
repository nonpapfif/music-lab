"""Read aligned note candidates from Music Copy's isolated local worker."""

import json
import math
import os
import subprocess
from pathlib import Path

from musiccopy.runtime import legacy_python
from stem_separation.runtime import ROOT, assets_root

from .note_model import NoteSpan

MODELS = {
    "bass": "bass_v2.pth",
    "guitar": "guitar_v1_5.pth",
    "keyboard": "other_v1_5.pth",
}


def validate_part_assets(part: str) -> tuple[Path, Path]:
    if part not in MODELS:
        raise ValueError("Unsupported Studio Tsumugi part")
    python = legacy_python()
    if not python.is_file() or not os.access(python, os.X_OK):
        raise FileNotFoundError(
            f"Tsumugi requires an executable Music Copy interpreter at {python}; set MCOPY_PYTHON"
        )
    assets = assets_root()
    if not (assets / "models/transcription" / MODELS[part]).is_file():
        raise FileNotFoundError(f"Tsumugi {part} checkpoint is missing under MCOPY_ASSETS_ROOT")
    if not (assets / "vendor/tsumugi").is_dir():
        raise FileNotFoundError("Tsumugi vendor code is missing under MCOPY_ASSETS_ROOT")
    return python, assets


def validate_bass_assets() -> tuple[Path, Path]:
    return validate_part_assets("bass")


def transcribe_bass(source: Path, output: Path, duration: float) -> list[NoteSpan]:
    return _transcribe(source, output, duration, "bass", validate_bass_assets())


def transcribe_part(source: Path, output: Path, duration: float, part: str) -> list[NoteSpan]:
    return _transcribe(source, output, duration, part, validate_part_assets(part))


def _transcribe(
    source: Path, output: Path, duration: float, part: str, runtime: tuple[Path, Path]
) -> list[NoteSpan]:
    python, assets = runtime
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
            part,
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
            f"Tsumugi {part} worker exited {result.returncode}: {detail[-1] if detail else 'no error text'}"
        )
    data = json.loads(output.read_text())
    if data.get("status") != "machine_candidates" or not isinstance(data.get("notes"), list):
        raise ValueError(f"Invalid Tsumugi {part} candidate document")
    spans = []
    for note in data["notes"]:
        pitch, start, end = note["pitch"], note["start_seconds"], note["end_seconds"]
        if (
            type(pitch) is not int
            or not 0 <= pitch <= 127
            or any(type(t) not in (int, float) or not math.isfinite(t) for t in (start, end))
            or not 0 <= start <= end
        ):
            raise ValueError(f"Invalid Tsumugi {part} note")
        if start == end:
            continue
        if start < duration:
            # The worker has no confidence field. This is a fixed, uncalibrated weight.
            spans.append(NoteSpan(pitch, start, min(end, duration), 0.5))
    return spans
