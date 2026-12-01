"""Resolve ToneDesk code, local inputs, and output folders."""

from pathlib import Path

from tone_common import local_path, music_asset, tone_model_paths

ROOT = Path(__file__).resolve().parent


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


MODEL_EXAMPLES, MODEL_RUNTIME, MODEL, MODEL_PYTHON = tone_model_paths(MUSIC, PROFILES)
