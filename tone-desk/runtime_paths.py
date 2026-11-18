"""Resolve ToneDesk code, local inputs, and output folders."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def local_path(variable: str, default: Path) -> Path:
    return Path(os.environ.get(variable, str(default))).expanduser().absolute()


MUSIC = local_path("TONEDESK_MUSIC_DIR", ROOT.parent.parent)
SETS = local_path("TONEDESK_SETS_DIR", ROOT / "Sets")
MODEL = local_path("TONEDESK_MODEL_DIR", ROOT / ".runtime/model-7b")
MODEL_PYTHON = local_path("TONEDESK_MODEL_PYTHON", ROOT / ".runtime/venv/bin/python")
QC_TOOLS = ROOT / "ToneDesk.app/Contents/MacOS"
QC_DRIVER = QC_TOOLS / "cortex-driver"
QC_RECALL = QC_TOOLS / "qc-recall"
