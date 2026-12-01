"""Resolve ToneDesk code, local inputs, and output folders."""

import os
from pathlib import Path

from tone_common import music_asset

ROOT = Path(__file__).resolve().parent


def local_path(variable: str, default: Path) -> Path:
    return Path(os.environ.get(variable, str(default))).expanduser().absolute()


MUSIC = local_path("TONEDESK_MUSIC_DIR", Path.home() / "Music")
SETS = local_path("TONEDESK_SETS_DIR", ROOT.parent / "runs" / "tone-sets")
LOCAL_PROFILES = ROOT.parent / "local-data" / "tone-desk"
BUNDLED_PROFILES = ROOT.parent.parent / "tone" / "tone-desk"
PROFILES = local_path(
    "TONEDESK_PROFILE_DIR",
    LOCAL_PROFILES if LOCAL_PROFILES.is_dir() else BUNDLED_PROFILES,
)


def music_input(relative: str) -> Path:
    if PROFILES == BUNDLED_PROFILES:
        return music_asset(MUSIC, relative)
    return MUSIC / relative


MODEL_EXAMPLES = PROFILES / "model-examples.json"
if not MODEL_EXAMPLES.is_file():
    MODEL_EXAMPLES = MODEL_EXAMPLES.with_name("model_examples.json")
MODEL_RUNTIME = MUSIC / "tone-desk" / ".runtime"
MODEL = local_path("TONEDESK_MODEL_DIR", MODEL_RUNTIME / "model-7b")
MODEL_PYTHON = local_path("TONEDESK_MODEL_PYTHON", MODEL_RUNTIME / "venv/bin/python")
