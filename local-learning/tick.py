"""Import fresh requests and run one local benchmark."""

import hashlib
import sys
import time
from pathlib import Path

from experiments.neural_followup import plan as plan_neural
from learning import atomic_write, lock, read_json, run_once, submit
from minifreak_g7 import CONTROL as MINIFREAK_CONTROL
from minifreak_g7 import NEURAL_PAUSED, NEURAL_READY

ROOT = Path(__file__).resolve().parent
STATE = ROOT / "state"
INBOX = ROOT / "experiments" / "requests"


def release_orphaned_neural_gate():
    if not NEURAL_PAUSED.exists() or NEURAL_READY.exists():
        return
    if not MINIFREAK_CONTROL.is_dir():
        return
    with lock(MINIFREAK_CONTROL / "controller.lock", wait=False) as claimed:
        if claimed is not None and NEURAL_PAUSED.exists() and not NEURAL_READY.exists():
            NEURAL_PAUSED.rename(NEURAL_READY)


def main():
    with lock(STATE / "tick.lock", wait=False) as claimed:
        if claimed is None:
            return
        atomic_write(STATE / "heartbeat.json", {"observed_at": time.time()})
        try:
            release_orphaned_neural_gate()
            plan_neural(STATE)
        except (OSError, ValueError, KeyError) as error:
            print(f"Neural planning deferred: {error}", file=sys.stderr, flush=True)
        try:
            seen = read_json(STATE / "admitted.json")
        except FileNotFoundError:
            seen = {}
        for path in sorted(INBOX.glob("*.json")):
            raw = path.read_bytes()
            revision = hashlib.sha256(raw).hexdigest()
            if seen.get(path.name) == revision:
                continue
            try:
                request = read_json(path)
                outcome = submit(STATE, [request])[0]["outcome"]
                print(f"{path.name}: {outcome}", flush=True)
            except (OSError, ValueError) as error:
                print(f"{path.name}: invalid request: {error}", file=sys.stderr, flush=True)
            seen[path.name] = revision
            atomic_write(STATE / "admitted.json", seen)
        result = run_once(STATE)
        if result["outcome"] not in ("idle", "busy"):
            print(result, flush=True)


if __name__ == "__main__":
    main()
