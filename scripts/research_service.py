from __future__ import annotations

import argparse
import json
import os
import plistlib
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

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
            "scripts.continuous_research",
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
    return subprocess.run(["launchctl", "print", TARGET], capture_output=True).returncode == 0


def start() -> None:
    if not (ROOT / "data/continuous-v1/banks.json").exists():
        raise FileNotFoundError("Run python -m scripts.prepare_research_data first")
    RUN.mkdir(parents=True, exist_ok=True)
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    PLIST.write_bytes(plistlib.dumps(service_definition()))
    if (RUN / "STOP").exists():
        (RUN / "STOP").unlink()
    if loaded():
        subprocess.run(["launchctl", "kickstart", TARGET], check=True)
    else:
        subprocess.run(["launchctl", "bootstrap", f"gui/{os.getuid()}", str(PLIST)], check=True)
    print(f"Started {LABEL}")


def stop() -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "STOP").write_text("Manual stop requested\n")
    if loaded():
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            status_path = RUN / "status.json"
            if status_path.exists() and json.loads(status_path.read_text()).get("status") in (
                "stopped",
                "error",
            ):
                break
            time.sleep(0.25)
        subprocess.run(["launchctl", "bootout", TARGET], check=True)
    print(f"Stopped and unloaded {LABEL}")


def status() -> dict[str, Any]:
    path = RUN / "status.json"
    result: dict[str, Any] = (
        json.loads(path.read_text()) if path.exists() else {"status": "not_started"}
    )
    result["service_loaded"] = loaded()
    if "updated_at" in result:
        updated = datetime.fromisoformat(result["updated_at"])
        result["heartbeat_age_seconds"] = (datetime.now(updated.tzinfo) - updated).total_seconds()
    pid = result.get("pid")
    alive = False
    if pid:
        try:
            os.kill(pid, 0)
            alive = True
        except ProcessLookupError:
            alive = False
    result["worker_pid_alive"] = alive
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Control the token-free local research service")
    parser.add_argument("action", choices=("start", "stop", "status"))
    args = parser.parse_args()
    if sys.platform != "darwin":
        raise RuntimeError("This service controller targets macOS launchd")
    if args.action == "start":
        start()
    elif args.action == "stop":
        stop()
    else:
        print(json.dumps(status(), indent=2))
