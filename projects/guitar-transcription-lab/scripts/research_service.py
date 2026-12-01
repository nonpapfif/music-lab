from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any

if __package__:
    from . import launchd_service
else:
    import launchd_service  # type: ignore[import-not-found, no-redef]

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/continuous"
LABEL = "com.elsholtzia.guitar-transcription.research"
TARGET = f"gui/{os.getuid()}/{LABEL}"
PLIST = Path.home() / "Library/LaunchAgents" / f"{LABEL}.plist"


def service_definition() -> dict[str, Any]:
    return {
        "Label": LABEL,
        "ProgramArguments": [
            "/usr/bin/caffeinate",
            "-i",
            str(ROOT / ".venv/bin/python"),
            "-u",
            "-m",
            "scripts.factorial_research",
        ],
        "WorkingDirectory": str(ROOT),
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "ThrottleInterval": 60,
        "ProcessType": "Standard",
        "LowPriorityIO": True,
        "EnvironmentVariables": {
            "PATH": "/opt/homebrew/bin:/usr/bin:/bin",
            "OMP_NUM_THREADS": "4",
            "OPENBLAS_NUM_THREADS": "4",
            "NUMBA_CACHE_DIR": str(ROOT / ".cache/numba"),
        },
        "StandardOutPath": str(RUN / "launcher.log"),
        "StandardErrorPath": str(RUN / "launcher-error.log"),
    }


def loaded() -> bool:
    return launchd_service.service_loaded(TARGET)


def start() -> None:
    if not (ROOT / "data/continuous-v1/banks.json").exists():
        raise FileNotFoundError("Run python -m scripts.prepare_research_data first")
    launchd_service.start_service(
        RUN, PLIST, TARGET, service_definition, loaded, check_stop_marker=True
    )
    print(f"Started {LABEL}")


def stop() -> None:
    launchd_service.stop_service(
        RUN,
        TARGET,
        "Manual stop requested\n",
        loaded,
        timeout=15,
        status=lambda: launchd_service.read_status(RUN),
    )
    print(f"Stopped and unloaded {LABEL}")


def status() -> dict[str, Any]:
    return launchd_service.service_status(RUN, loaded, clock=datetime)


if __name__ == "__main__":
    launchd_service.main(
        "Control the token-free local research service", start, stop, status, macos_only=True
    )
