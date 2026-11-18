"""Paths and process isolation for the Music Copy workflow."""

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMANDS = {
    "copy": ("music_copy.py", "Run the Music Copy pipeline and inspect or resume a run"),
    "separation": ("scripts/separation_orchestrator.py", "Check or run a local-first stem plan"),
    "verify": ("scripts/check_real_score.py", "Evaluate a score candidate against frozen evidence"),
    "supervise": ("scripts/test_supervisor.py", "Run the offline score verification supervisor"),
}


def assets_root() -> Path:
    return Path(os.environ.get("MCOPY_ASSETS_ROOT", str(ROOT))).expanduser().absolute()


def legacy_python() -> Path:
    default = assets_root() / "environments/musiccopy/bin/python"
    return Path(os.environ.get("MCOPY_PYTHON", str(default))).expanduser().absolute()


def configuration() -> Path:
    return Path(os.environ.get("MCOPY_CONFIG", str(ROOT / "config.json"))).expanduser()


def launch(command: str, args: list[str]) -> int:
    entry, _ = COMMANDS[command]
    python = legacy_python()
    if not python.is_file():
        raise FileNotFoundError(f"Music Copy Python is unavailable at {python}. Set MCOPY_PYTHON.")
    return subprocess.call([str(python), str(ROOT / entry), *args])
