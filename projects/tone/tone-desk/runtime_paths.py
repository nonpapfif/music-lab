"""Resolve ToneDesk code, local inputs, and output folders."""

import os
from pathlib import Path

from tone_common import music_asset

ROOT = Path(__file__).resolve().parent


def local_path(variable: str, default: Path) -> Path:
    return Path(os.environ.get(variable, str(default))).expanduser().absolute()


MUSIC = local_path("TONEDESK_MUSIC_DIR", Path.home() / "Music")
SETS = local_path("TONEDESK_SETS_DIR", ROOT / "sets")
PROFILES = ROOT
MODEL_EXAMPLES = ROOT / "model-examples.json"
if not MODEL_EXAMPLES.is_file():
    MODEL_EXAMPLES = MODEL_EXAMPLES.with_name("model_examples.json")
MODEL_RUNTIME = MUSIC / "tone-desk" / ".runtime"
MODEL = local_path("TONEDESK_MODEL_DIR", MODEL_RUNTIME / "model-7b")
MODEL_PYTHON = local_path("TONEDESK_MODEL_PYTHON", MODEL_RUNTIME / "venv/bin/python")


def music_input(relative: str) -> Path:
    return music_asset(MUSIC, relative)
