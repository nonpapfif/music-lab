from __future__ import annotations

import argparse
import json
import os
import plistlib
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from scripts.research_service import service_definition

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/pre-review-v1"
LABEL = "com.elsholtzia.guitar-transcription.simulation"
TARGET = f"gui/{os.getuid()}/{LABEL}"
PLIST = Path.home() / "Library/LaunchAgents" / f"{LABEL}.plist"


def definition() -> dict[str, Any]:
    result = service_definition()
    result.update(
        Label=LABEL,
        ProgramArguments=result["ProgramArguments"][:-1] + ["scripts.pre_review", "--watch"],
        StandardOutPath=str(RUN / "launcher.log"),
        StandardErrorPath=str(RUN / "launcher-error.log"),
    )
    result["EnvironmentVariables"].update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    return result


def loaded() -> bool:
    return subprocess.run(["launchctl", "print", TARGET], capture_output=True).returncode == 0


def status() -> dict[str, Any]:
    path = RUN / "status.json"
    result: dict[str, Any] = (
        json.loads(path.read_text()) if path.exists() else {"status": "not_started"}
    )
    result["service_loaded"] = loaded()
    if "updated_at" in result:
        updated = datetime.fromisoformat(result["updated_at"])
        result["heartbeat_age_seconds"] = (datetime.now(updated.tzinfo) - updated).total_seconds()
    alive = False
    if result.get("pid"):
        try:
            os.kill(result["pid"], 0)
            alive = True
        except ProcessLookupError:
            alive = False
    result["worker_pid_alive"] = alive
    return result


def start() -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    PLIST.write_bytes(plistlib.dumps(definition()))
    (RUN / "STOP").unlink(missing_ok=True)
    if loaded():
        subprocess.run(["launchctl", "kickstart", TARGET], check=True)
    else:
        subprocess.run(["launchctl", "bootstrap", f"gui/{os.getuid()}", str(PLIST)], check=True)


def stop() -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "STOP").write_text("Manual simulation stop requested\n")
    if loaded():
        subprocess.run(["launchctl", "bootout", TARGET], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Control the local simulation-only launch agent")
    parser.add_argument("action", choices=("start", "stop", "status"))
    action = parser.parse_args().action
    if action == "start":
        start()
    elif action == "stop":
        stop()
    else:
        print(json.dumps(status(), indent=2))
