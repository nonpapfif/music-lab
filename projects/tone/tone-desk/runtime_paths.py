"""Resolve ToneDesk code, local inputs, and output folders."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def local_path(variable: str, default: Path) -> Path:
    return Path(os.environ.get(variable, str(default))).expanduser().absolute()


MUSIC = local_path("TONEDESK_MUSIC_DIR", Path.home() / "Music")
SETS = local_path("TONEDESK_SETS_DIR", ROOT / "sets")
MODEL_RUNTIME = MUSIC / "tone-desk" / ".runtime"
MODEL = local_path("TONEDESK_MODEL_DIR", MODEL_RUNTIME / "model-7b")
MODEL_PYTHON = local_path("TONEDESK_MODEL_PYTHON", MODEL_RUNTIME / "venv/bin/python")



def music_input(relative: str) -> Path:
    parts = Path(relative).parts
    if not parts:
        return MUSIC
    top = {
        "MusicCopyLab": "rearrange",
        "Mantra - KICK BACK and Universe Reference": "mantra-kick-back-and-universe-reference",
    }.get(parts[0], parts[0])
    canonical = MUSIC.joinpath(top, *parts[1:])
    return canonical if canonical.exists() else MUSIC / relative
