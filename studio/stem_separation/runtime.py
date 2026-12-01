"""Resolve model assets and start separation modules in their own interpreters."""

import hashlib
import os
import shutil
import subprocess
import sys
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
    return Path(os.environ.get("MCOPY_ASSETS_ROOT", str(ROOT))).expanduser().absolute()


def module_command(
    python: Path | str, name: str, *, isolated: bool = False, unbuffered: bool = False
) -> list[str]:
    return [
        str(python),
        "-I" if isolated else "-P",
        *(["-u"] if unbuffered else []),
        str(PACKAGE / "runtime.py"),
        name,
    ]


if __name__ == "__main__":
    import importlib.util
    import runpy

    # Make only this package visible to the child interpreter.
    name = sys.argv.pop(1)
    spec = importlib.util.spec_from_file_location("stem_separation", PACKAGE / "__init__.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    runpy.run_module(f"stem_separation.{name}", run_name="__main__", alter_sys=True)
