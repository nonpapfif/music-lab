"""Resolve ToneDesk code, local inputs, and output folders."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def local_path(variable: str, default: Path) -> Path:
    return Path(os.environ.get(variable, str(default))).expanduser().absolute()


MUSIC = local_path("TONEDESK_MUSIC_DIR", ROOT.parent.parent.parent)
SETS = local_path("TONEDESK_SETS_DIR", ROOT.parent / "runs" / "tone-sets")
PROFILES = local_path("TONEDESK_PROFILE_DIR", ROOT.parent / "local-data" / "tone-desk")
MODEL_RUNTIME = MUSIC / "tone-desk" / ".runtime"
MODEL = local_path("TONEDESK_MODEL_DIR", MODEL_RUNTIME / "model-7b")
MODEL_PYTHON = local_path("TONEDESK_MODEL_PYTHON", MODEL_RUNTIME / "venv/bin/python")
