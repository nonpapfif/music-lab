from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any

from scripts import launchd_service
from scripts.research_service import service_definition

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/pre-review-v1"
LABEL = "com.elsholtzia.guitar-transcription.simulation"
TARGET = f"gui/{os.getuid()}/{LABEL}"
PLIST = Path.home() / "Library/LaunchAgents" / f"{LABEL}.plist"


def definition() -> dict[str, Any]:
    result = launchd_service.variant_definition(
        service_definition(), LABEL, RUN, ["scripts.pre_review", "--watch"]
    )
    result["EnvironmentVariables"].update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    return result


def loaded() -> bool:
    return launchd_service.service_loaded(TARGET)


def status() -> dict[str, Any]:
    return launchd_service.service_status(RUN, loaded, clock=datetime)


def start() -> None:
    launchd_service.start_service(RUN, PLIST, TARGET, definition, loaded)


def stop() -> None:
    launchd_service.stop_service(RUN, TARGET, "Manual simulation stop requested\n", loaded)


if __name__ == "__main__":
    launchd_service.main("Control the local simulation-only launch agent", start, stop, status)
