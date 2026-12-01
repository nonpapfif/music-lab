"""Common launchctl operations for the local research services."""

from __future__ import annotations

import argparse
import json
import os
import plistlib
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


def variant_definition(
    definition: dict[str, Any], label: str, run: Path, arguments: list[str]
) -> dict[str, Any]:
    definition.update(
        Label=label,
        ProgramArguments=definition["ProgramArguments"][:-1] + arguments,
        StandardOutPath=str(run / "launcher.log"),
        StandardErrorPath=str(run / "launcher-error.log"),
    )
    return definition


def service_loaded(target: str) -> bool:
    return subprocess.run(["launchctl", "print", target], capture_output=True).returncode == 0


def read_status(run: Path) -> dict[str, Any]:
    path = run / "status.json"
    return json.loads(path.read_text()) if path.exists() else {"status": "not_started"}


def service_status(
    run: Path, loaded: Callable[[], bool], *, clock: type[datetime] | None = None
) -> dict[str, Any]:
    result = read_status(run)
    result["service_loaded"] = loaded()
    if clock is not None and "updated_at" in result:
        updated = clock.fromisoformat(result["updated_at"])
        result["heartbeat_age_seconds"] = (clock.now(updated.tzinfo) - updated).total_seconds()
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


def start_service(
    run: Path,
    plist: Path,
    target: str,
    definition: Callable[[], dict[str, Any]],
    loaded: Callable[[], bool],
    *,
    check_stop_marker: bool = False,
) -> None:
    run.mkdir(parents=True, exist_ok=True)
    plist.parent.mkdir(parents=True, exist_ok=True)
    plist.write_bytes(plistlib.dumps(definition()))
    marker = run / "STOP"
    if check_stop_marker:
        if marker.exists():
            marker.unlink()
    else:
        marker.unlink(missing_ok=True)
    if loaded():
        subprocess.run(["launchctl", "kickstart", target], check=True)
    else:
        subprocess.run(["launchctl", "bootstrap", f"gui/{os.getuid()}", str(plist)], check=True)


def stop_service(
    run: Path,
    target: str,
    message: str,
    loaded: Callable[[], bool],
    *,
    timeout: int = 0,
    status: Callable[[], dict[str, Any]] | None = None,
) -> None:
    run.mkdir(parents=True, exist_ok=True)
    (run / "STOP").write_text(message)
    if not loaded():
        return
    if status is not None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and status().get("status") not in ("stopped", "error"):
            time.sleep(0.25)
    subprocess.run(["launchctl", "bootout", target], check=True)


@dataclass
class NoteService:
    """Keep the two note experiments mutually exclusive with the other workers."""

    run: Path
    data: Path
    label: str
    worker: str
    other_note_label: str
    version: str
    base_definition: Callable[[], dict[str, Any]]
    target: str = field(init=False)
    plist: Path = field(init=False)

    def __post_init__(self) -> None:
        self.target = f"gui/{os.getuid()}/{self.label}"
        self.plist = Path.home() / "Library/LaunchAgents" / f"{self.label}.plist"

    def definition(self) -> dict[str, Any]:
        return variant_definition(self.base_definition(), self.label, self.run, [self.worker])

    def loaded(self) -> bool:
        return service_loaded(self.target)

    def status(self) -> dict[str, Any]:
        return dict(service_status(self.run, self.loaded))

    def start(self) -> None:
        if not (self.data / "manifest.json").exists():
            raise FileNotFoundError("Run python -m scripts.prepare_note_data first")
        for label in ("research", "simulation", self.other_note_label):
            legacy = f"gui/{os.getuid()}/com.elsholtzia.guitar-transcription.{label}"
            if service_loaded(legacy):
                raise RuntimeError(
                    "Stop the legacy research and simulation services before starting "
                    f"{self.version}"
                )
        start_service(self.run, self.plist, self.target, self.definition, self.loaded)

    def stop(self) -> None:
        stop_service(
            self.run,
            self.target,
            "Manual note experiment stop requested\n",
            self.loaded,
            timeout=20,
            status=self.status,
        )


def main(
    description: str,
    start: Callable[[], None],
    stop: Callable[[], None],
    status: Callable[[], dict[str, Any]],
    *,
    macos_only: bool = False,
) -> None:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("action", choices=("start", "stop", "status"))
    action = parser.parse_args().action
    if macos_only and sys.platform != "darwin":
        raise RuntimeError("This service controller targets macOS launchd")
    if action == "start":
        start()
    elif action == "stop":
        stop()
    else:
        print(json.dumps(status(), indent=2))
