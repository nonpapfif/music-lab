from __future__ import annotations

import argparse
import json
import os
import plistlib
import subprocess
import time
from pathlib import Path
from typing import Any

from scripts.note_negative_research import RUN
from scripts.prepare_note_data import DATA
from scripts.research_service import service_definition

LABEL = "com.elsholtzia.guitar-transcription.note-noise-v3"
TARGET = f"gui/{os.getuid()}/{LABEL}"
PLIST = Path.home() / "Library/LaunchAgents" / f"{LABEL}.plist"


def definition() -> dict[str, Any]:
    result = service_definition()
    result.update(
        Label=LABEL,
        ProgramArguments=result["ProgramArguments"][:-1] + ["scripts.note_negative_research"],
        StandardOutPath=str(RUN / "launcher.log"),
        StandardErrorPath=str(RUN / "launcher-error.log"),
    )
    return result


def loaded() -> bool:
    return subprocess.run(["launchctl", "print", TARGET], capture_output=True).returncode == 0


def status() -> dict[str, Any]:
    path = RUN / "status.json"
    result: dict[str, Any] = (
        json.loads(path.read_text()) if path.exists() else {"status": "not_started"}
    )
    result["service_loaded"] = loaded()
    alive = False
    if result.get("pid"):
        try:
            os.kill(result["pid"], 0)
            alive = True
        except ProcessLookupError:
            alive = False
    result["worker_pid_alive"] = alive
    return dict(result)


def start() -> None:
    if not (DATA / "manifest.json").exists():
        raise FileNotFoundError("Run python -m scripts.prepare_note_data first")
    for label in ("research", "simulation", "note-v2"):
        legacy = f"gui/{os.getuid()}/com.elsholtzia.guitar-transcription.{label}"
        if subprocess.run(["launchctl", "print", legacy], capture_output=True).returncode == 0:
            raise RuntimeError(
                "Stop the legacy research and simulation services before starting v3"
            )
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
    (RUN / "STOP").write_text("Manual note experiment stop requested\n")
    if loaded():
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and status().get("status") not in ("stopped", "error"):
            time.sleep(0.25)
        subprocess.run(["launchctl", "bootout", TARGET], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Control the matched-band negative experiment")
    parser.add_argument("action", choices=("start", "stop", "status"))
    action = parser.parse_args().action
    if action == "start":
        start()
    elif action == "stop":
        stop()
    else:
        print(json.dumps(status(), indent=2))
