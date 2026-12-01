"""Resolve ToneDesk code, local inputs, and output folders."""

from pathlib import Path

from tone_common import local_path, music_asset, tone_model_paths

ROOT = Path(__file__).resolve().parent


MUSIC = local_path("TONEDESK_MUSIC_DIR", Path.home() / "Music")
SETS = local_path("TONEDESK_SETS_DIR", ROOT / "sets")
PROFILES = ROOT
MODEL_EXAMPLES, MODEL_RUNTIME, MODEL, MODEL_PYTHON = tone_model_paths(MUSIC, PROFILES)


def music_input(relative: str) -> Path:
    return music_asset(MUSIC, relative)
