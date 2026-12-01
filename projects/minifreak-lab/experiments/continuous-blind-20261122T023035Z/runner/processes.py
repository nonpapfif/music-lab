"""Launch the trusted VST and isolated numeric worker with disjoint pipe ends."""

import os
import subprocess
import sys
import time

from policy import PYTHON, ROOT, broker_policy, worker_policy

sys.path.insert(0, str(ROOT / "shared"))
from core import atomic_bytes, read_json

SANDBOX = "/usr/bin/sandbox-exec"
ENV = {key: os.environ[key] for key in ("HOME", "USER", "LOGNAME", "PATH", "TMPDIR")
       if key in os.environ}
ENV.update({"LC_ALL": "C", "PYTHONUNBUFFERED": "1", "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"})


def isolated_worker(script, public, work, mode, args, bank=(), has_target=False, progress=None):
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    controls = work.parent / "controls"
    controls.mkdir(mode=0o700, exist_ok=True)
    worker_sb = controls / "worker.sb"
    broker_sb = controls / "broker.sb"
    atomic_bytes(worker_sb, worker_policy(public, work, bank).encode())
    atomic_bytes(broker_sb, broker_policy(public, has_target).encode())
    rr, rw, pr, pw = [*os.pipe(), *os.pipe()]
    fds = {rr, rw, pr, pw}
    broker = worker = None
    try:
        with (controls / "broker.log").open("ab") as renderer_log, (
            controls / "worker.log"
        ).open("ab") as worker_log:
            broker = subprocess.Popen(
                [SANDBOX, "-f", str(broker_sb), str(PYTHON), "-I", "-B", "-u",
                 str(ROOT / "runner/broker.py"), str(public / "public.mid"),
                 str(public / "reference.wav") if has_target else "-", mode, str(rr), str(pw)],
                cwd="/", env=ENV, stdin=subprocess.DEVNULL, stdout=renderer_log,
                stderr=renderer_log, pass_fds=(rr, pw),
            )
            os.close(rr)
            os.close(pw)
            fds.difference_update({rr, pw})
            worker = subprocess.Popen(
                [SANDBOX, "-f", str(worker_sb), str(PYTHON), "-I", "-B", "-u",
                 str(ROOT / "b" / script), str(public), str(work), *map(str, args),
                 str(rw), str(pr)], cwd="/", env=ENV, stdin=subprocess.DEVNULL,
                stdout=worker_log, stderr=worker_log, pass_fds=(rw, pr),
            )
            os.close(rw)
            os.close(pr)
            fds.clear()
            last_change = time.monotonic()
            last = None
            while worker.poll() is None:
                state_path = work / "status.json"
                state = read_json(state_path) if state_path.is_file() else {}
                if state != last:
                    last = state
                    last_change = time.monotonic()
                    if progress:
                        progress({"worker_pid": worker.pid, "broker_pid": broker.pid, **state})
                if time.monotonic() - last_change > 150:
                    raise TimeoutError("Isolated worker stopped advancing for 150 seconds")
                try:
                    worker.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
            if worker.returncode:
                raise RuntimeError(f"Isolated {script} worker failed, see {controls / 'worker.log'}")
            if broker.wait(timeout=20):
                raise RuntimeError(f"VST broker failed, see {controls / 'broker.log'}")
            state = read_json(work / "status.json")
            if progress:
                progress({"worker_pid": worker.pid, "broker_pid": broker.pid, **state})
            return state
    finally:
        for fd in fds:
            os.close(fd)
        for process in (worker, broker):
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
