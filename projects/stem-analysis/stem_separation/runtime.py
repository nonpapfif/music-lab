"""Resolve the model assets and the optional legacy workflow root."""

import os
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from unicodedata import normalize

PACKAGE = Path(__file__).resolve().parent
RESOURCES = PACKAGE / "config"


def now() -> str:
    return datetime.now(UTC).isoformat()


def output_path_key(path: Path) -> tuple[str, str]:
    parent = normalize("NFC", str(path.parent.resolve())).casefold()
    return parent, normalize("NFC", path.name).casefold()


def keep_awake_until_exit(pid: int) -> None:
    if shutil.which("caffeinate"):
        subprocess.Popen(
            ["caffeinate", "-i", "-w", str(pid)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )


if __package__ == "musiccopy.separation":
    from musiccopy.runtime import ROOT
    from musiccopy.runtime import assets_root as _legacy_assets_root

    def assets_root() -> Path:
        return _legacy_assets_root()

else:
    ROOT = PACKAGE.parent

    def assets_root() -> Path:
        return Path(os.environ.get("STEM_ANALYSIS_ASSETS_ROOT", str(ROOT))).expanduser().absolute()


def engine_environment() -> dict[str, str]:
    env = os.environ.copy()
    if __package__ == "musiccopy.separation":
        return env
    root = str(PACKAGE.parent)
    env["PYTHONPATH"] = os.pathsep.join(
        [root, *([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])]
    )
    return env


def model_worker_command(python: Path) -> list[str]:
    if __package__ == "musiccopy.separation":
        return [str(python), "-u", "-m", "musiccopy.separation.separation_model_worker"]

    # Make only this package visible to the dedicated model interpreter.
    bootstrap = """
import importlib.util
import runpy
import sys
from pathlib import Path

package = Path(sys.argv.pop(1))
spec = importlib.util.spec_from_file_location("stem_separation", package / "__init__.py")
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
runpy.run_module("stem_separation.separation_model_worker", run_name="__main__")
"""
    return [str(python), "-I", "-u", "-c", bootstrap, str(PACKAGE)]
