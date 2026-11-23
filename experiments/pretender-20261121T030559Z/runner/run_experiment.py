"""Run the fixed experiment once as a launchd job and persist its exit status."""

import json
import os
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNNER = ROOT / "runner"
STATUS = RUNNER / "status.json"
DEADLINE = datetime(2026, 11, 21, 5, 6, tzinfo=UTC).timestamp()
START = time.time()


def store(state: str, stage: str, **facts: object) -> None:
    values = {
        "state": state,
        "stage": stage,
        "pid": os.getpid(),
        "started_utc": datetime.fromtimestamp(START, UTC).isoformat(),
        "as_of_utc": datetime.now(UTC).isoformat(),
        "target_video": "TQ8WlA2GXbk",
        "target_seconds": [209, 229],
        "deadline_utc": datetime.fromtimestamp(DEADLINE, UTC).isoformat(),
        **facts,
    }
    draft = STATUS.with_suffix(".tmp")
    draft.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")
    draft.replace(STATUS)


def main() -> int:
    os.umask(0o077)
    with (RUNNER / "started.lock").open("x") as handle:
        handle.write(str(os.getpid()))
    plan = json.loads((RUNNER / "commands.json").read_text())
    stage = "startup"
    try:
        for task in plan:
            stage = task["stage"]
            log_path = RUNNER / f"{stage}.log"
            with log_path.open("xb", buffering=0) as log:
                proc = subprocess.Popen(
                    task["argv"],
                    cwd="/",
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                store("running", stage, child_pid=proc.pid, log=str(log_path))
                try:
                    code = proc.wait(timeout=max(1.0, DEADLINE - 10 - time.time()))
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=max(0.01, min(8, DEADLINE - time.time())))
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
                    raise
            if code:
                raise RuntimeError(f"{stage} exited with code {code}; see {log_path}")
            for item in task.get("expected", []):
                path = ROOT / item
                if not path.is_file() or not path.stat().st_size:
                    raise FileNotFoundError(f"{stage} produced no {path}")
        store("finished", stage, output_dir=str(ROOT / "delivery"))
        return 0
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        store("failed", stage, error=f"{type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
