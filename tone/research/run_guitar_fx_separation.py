"""Run existing guitar separation batches under the shared worker queue and lock."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

WORKER = "acc-guitar-fx"
MODEL = "guitar-bsroformer"


def queue_lines(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def worker(line: str) -> str:
    return line.split()[0]


def write_queue(path: Path, lines: list[str]) -> None:
    temporary = path.with_name(f".{path.name}-{os.getpid()}")
    temporary.write_text("".join(line+"\n" for line in lines))
    temporary.replace(path)


def reserve_next(reservation: Path, lines: list[str]) -> None:
    if lines:
        write_queue(reservation, [lines[0]])
    elif reservation.exists() and reservation.read_text().split()[:1] == [WORKER]:
        reservation.unlink()


def run_one(root: Path, *, exclusive_window: bool = False) -> int:
    """Use one turn; a supervisor-granted window may cover multiple batches."""
    shared = root.parent
    lock = shared/"sep.lock"
    reservation = shared/"sep.reserved"
    queue = shared/"sep.queue"
    output = root/"round2"/"sep"
    # Do not touch another worker's reservation or lock before acquisition.
    if reservation.exists() and reservation.read_text().split()[:1] != [WORKER]:
        print("Reserved for another worker", flush=True)
        return 75
    pending = []
    order = {"train": 0, "tune": 1, "test": 2}
    manifests = sorted(output.glob("*/manifest.json"),
                       key=lambda p: (order[p.parent.name.split("-")[0]], p.parent.name))
    for manifest in manifests:
        receipt = manifest.parent/"separated"/"manifest.json"
        if not receipt.exists() or json.loads(receipt.read_text())["status"] != "completed":
            pending.append(manifest.parent)
    if not pending:
        print("No pending separation batches", flush=True)
        return 0
    try:
        lock.mkdir()
    except FileExistsError:
        print("Shared separation lock is held", flush=True)
        return 75
    owner = lock/"owner"
    started = datetime.datetime.now().astimezone().isoformat()
    began = time.monotonic()
    identity = f"{WORKER} PID={os.getpid()} start={started}"
    try:
        owner.write_text(identity+"\n")
        if reservation.exists() and reservation.read_text().split()[:1] != [WORKER]:
            print("Reservation appeared before model start", flush=True)
            return 75
        lines = queue_lines(queue)
        entry = next((line for line in lines if worker(line) == WORKER), WORKER)
        if lines and worker(lines[0]) != WORKER:
            print("Another worker is first in queue", flush=True)
            return 75
        if queue.exists():
            lines = [line for line in lines if worker(line) != WORKER]
            write_queue(queue, lines)
        reserve_next(reservation, lines)
        assets = Path(os.environ["MCOPY_ASSETS_ROOT"])
        python = assets/"environments/msst/bin/python"
        studio = Path(__file__).resolve().parents[2]/"studio"
        for i, batch in enumerate(pending):
            before = time.monotonic()
            args = [str(python), "-m", "stem_separation.local_separate", "--model", MODEL,
                    "--input", str(batch/"mix.wav"), "--output", str(batch/"separated"),
                    "--targets", "guitar"]
            (batch/"command.json").write_text(json.dumps(args, indent=2))
            with (batch/"separator.log").open("a") as log:
                log.write(identity+"\n")
                log.flush()
                proc = subprocess.Popen(args, cwd=studio, stdout=log, stderr=subprocess.STDOUT,
                                        env=os.environ)
                try:
                    proc.wait()
                except KeyboardInterrupt:
                    # Keep the lock until the already-started model has actually exited.
                    proc.wait()
                    raise
            duration = time.monotonic()-before
            print(batch.name, "exit", proc.returncode, "elapsed", round(duration, 1), flush=True)
            if proc.returncode:
                return int(proc.returncode)
            if i == len(pending)-1:
                return 0
            lines = queue_lines(queue)
            # Leave a safety margin before the 60-minute turn limit.
            elapsed = time.monotonic()-began
            if (lines and not exclusive_window) or elapsed + max(600, 1.5*duration) >= 3600:
                if not any(worker(line) == WORKER for line in lines):
                    lines.append(entry)
                write_queue(queue, lines)
                reserve_next(reservation, lines)
                print("Yielding shared turn with pending batches", flush=True)
                return 75
        return 0
    finally:
        # Only remove the lock we created; fail closed if an owner file was replaced.
        if owner.exists() and owner.read_text().strip() == identity:
            owner.unlink()
            lock.rmdir()
        else:
            print("Lock owner changed; notify the supervisor", file=sys.stderr, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--exclusive-window", action="store_true",
                        help="Use only with a supervisor-granted multi-batch turn")
    args = parser.parse_args()
    raise SystemExit(run_one(args.root, exclusive_window=args.exclusive_window))
