"""Local assets used by the migrated Music Copy transcription workers."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def assets_root() -> Path:
    return Path(os.environ.get("MCOPY_ASSETS_ROOT", str(ROOT))).expanduser().absolute()
