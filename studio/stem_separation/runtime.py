"""Resolve the model assets and the optional legacy workflow root."""

import hashlib
import os
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from unicodedata import normalize

PACKAGE = Path(__file__).resolve().parent
RESOURCES = PACKAGE / "config"
ROOT = PACKAGE.parent


def now() -> str:
    return datetime.now(UTC).isoformat()


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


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


def assets_root() -> Path:
    primary = os.environ.get("MCOPY_ASSETS_ROOT")
    secondary = os.environ.get("STEM_ANALYSIS_ASSETS_ROOT")
    if (
        primary is not None
        and secondary is not None
        and (Path(primary).expanduser().resolve() != Path(secondary).expanduser().resolve())
    ):
        raise RuntimeError(
            "MCOPY_ASSETS_ROOT and STEM_ANALYSIS_ASSETS_ROOT point to different paths"
        )
    selected = primary if primary is not None else secondary
    return ROOT if selected is None else Path(selected).expanduser().absolute()


def engine_environment(*, exclude: Path | None = None) -> dict[str, str]:
    env = os.environ.copy()
    inherited = env.get("PYTHONPATH")
    paths = inherited.split(os.pathsep) if inherited else []
    if exclude is not None:
        paths = [path for path in paths if not (exclude / path).resolve().is_relative_to(exclude)]
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), *paths])
    return env


def model_worker_command(python: Path) -> list[str]:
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
