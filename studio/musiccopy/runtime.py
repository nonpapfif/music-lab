"""Paths and process isolation for the Music Copy workflow."""

import os
import subprocess
from pathlib import Path

from stem_separation.runtime import ROOT, assets_root, engine_environment

COMMANDS = {
    "copy": ("musiccopy.workflow", "Run the Music Copy pipeline and inspect or resume a run"),
    "separation": (
        "stem_separation.separation_orchestrator",
        "Check or run a local-first stem plan",
    ),
}


def legacy_python() -> Path:
    default = assets_root() / "environments/musiccopy/bin/python"
    return Path(os.environ.get("MCOPY_PYTHON", str(default))).expanduser().absolute()


def configuration() -> Path:
    assets_root()
    return Path(os.environ.get("MCOPY_CONFIG", str(ROOT / "config.json"))).expanduser()


def launch(command: str, args: list[str]) -> int:
    entry, _ = COMMANDS[command]
    python = legacy_python()
    if not python.is_file():
        raise FileNotFoundError(f"Music Copy Python is unavailable at {python}. Set MCOPY_PYTHON.")
    return subprocess.call([str(python), "-P", "-m", entry, *args], env=engine_environment())
