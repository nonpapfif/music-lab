"""Run one blind pipeline instance and preserve durable target and first-submission state."""

import datetime
import fcntl
import os
import plistlib
import secrets
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from policy import BASE, PYTHON, ROOT, VENDOR, broker_policy, clauses, paths_with_aliases
from policy import worker_policy

sys.path.insert(0, str(ROOT / "shared"))
from core import PLUGIN, atomic_bytes, atomic_json, file_digest, read_json

SANDBOX = "/usr/bin/sandbox-exec"
LABEL = "local.minifreak.blind-factory.20261121t163938z"
TRAIN_COUNT = 384
SECONDS = 3600
MIN_SCORED = 1000
PILOT_SECONDS = 8
PILOT_TRAIN_COUNT = 48
PILOTS = ("bass", "pad")
ROLES = ("bass", "lead", "pluck", "pad")
ENV = {
    key: os.environ[key]
    for key in ("HOME", "USER", "LOGNAME", "PATH", "TMPDIR")
    if key in os.environ
}
ENV.update({
    "LC_ALL": "C", "PYTHONUNBUFFERED": "1", "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
})


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def a_command(case, stage, *options):
    policy = BASE + clauses("deny", "file-write*", "subpath",
                            paths_with_aliases([VENDOR, case / "sealed"])) if stage == "evaluate"         else BASE + clauses("deny", "file-write*", "subpath", paths_with_aliases([VENDOR]))
    policy_file = ROOT / "runner" / f"a-{stage}.sb"
    atomic_bytes(policy_file, policy.encode())
    with (case / "a.log").open("ab") as log:
        subprocess.run(
            [SANDBOX, "-f", str(policy_file), str(PYTHON), "-I", "-B", "-u",
             str(ROOT / "a/organizer.py"), stage, str(case), *options],
            stdout=log, stderr=log, stdin=subprocess.DEVNULL, cwd="/", env=ENV,
            check=True, timeout=1200,
        )


def status(case, info):
    return {"case": case.name, **info, "updated_utc": utc()}


def running_worker(case, queue_status, seconds, train_count, seed, attempt):
    work, public = case / "work", case / "public"
    work.mkdir(mode=0o700, exist_ok=True)
    solver_profile, broker_profile = case / "worker.sb", case / "broker.sb"
    atomic_bytes(solver_profile, worker_policy(public, work).encode())
    atomic_bytes(broker_profile, broker_policy(public).encode())
    request_read, request_write = os.pipe()
    reply_read, reply_write = os.pipe()
    file_descriptors = {request_read, request_write, reply_read, reply_write}
    broker = None
    worker = None
    try:
        with (case / "broker.log").open("ab") as broker_log, (case / "worker.log").open("ab") as worker_log:
            broker = subprocess.Popen(
                [SANDBOX, "-f", str(broker_profile), str(PYTHON), "-I", "-B", "-u",
                 str(ROOT / "runner/broker.py"), str(public / "public.mid"),
                 str(request_read), str(reply_write)],
                stdout=broker_log, stderr=broker_log, stdin=subprocess.DEVNULL, cwd="/", env=ENV,
                pass_fds=(request_read, reply_write),
            )
            for fd in (request_read, reply_write):
                os.close(fd)
                file_descriptors.remove(fd)
            worker = subprocess.Popen(
                [SANDBOX, "-f", str(solver_profile), str(PYTHON), "-I", "-B", "-u",
                 str(ROOT / "b/search.py"), str(public), str(work), str(seconds),
                 str(train_count), str(seed), str(request_write), str(reply_read)],
                stdout=worker_log, stderr=worker_log, stdin=subprocess.DEVNULL, cwd="/", env=ENV,
                pass_fds=(request_write, reply_read),
            )
            for fd in (request_write, reply_read):
                os.close(fd)
                file_descriptors.remove(fd)
            started = recent = time.monotonic()
            fingerprint = None
            while worker.poll() is None:
                try:
                    state = read_json(work / "status.json")
                except FileNotFoundError:
                    state = {"state": "worker_starting"}
                current = (state.get("timestamp_utc"), state.get("target_trials"))
                if current != fingerprint:
                    fingerprint = current
                    recent = time.monotonic()
                    atomic_json(queue_status, status(case, {
                        **state, "orchestrator_pid": os.getpid(), "worker_pid": worker.pid,
                        "broker_pid": broker.pid, "attempt": attempt,
                    }))
                if time.monotonic() - recent > 150 or time.monotonic() - started > seconds * 1.5 + 180:
                    raise TimeoutError("Worker did not advance within its allotted real-time budget")
                try:
                    worker.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
            if (work / "first.json").is_file():
                return
            if worker.returncode or broker.wait(timeout=20):
                raise RuntimeError("Solver or VST broker exited before the first submission")
            raise RuntimeError("Worker exited without a first submission")
    finally:
        for fd in file_descriptors:
            os.close(fd)
        for process in (worker, broker):
            if process and process.poll() is None:
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def check_seal(case, folder, seconds):
    seal = read_json(folder / "first.json")
    if seal["active_search_seconds"] < seconds:
        raise RuntimeError("First submission is below the productive-time requirement")
    if seconds >= SECONDS and seal["target_scored"] < MIN_SCORED:
        raise RuntimeError("First submission is below the scored trial requirement")
    for root, path, expected in (
        (folder, "candidate.vstpreset", "candidate_sha256"),
        (folder, "init.vstpreset", "baseline_sha256"),
        (case / "public", "reference.wav", "public_wav_sha256"),
        (case / "public", "public.mid", "public_midi_sha256"),
    ):
        if file_digest(root / path) != seal[expected]:
            raise RuntimeError("First submission or public inputs changed after sealing")
    return seal


def freeze(case, seconds):
    work, sealed = case / "work", case / "sealed"
    if sealed.is_dir():
        return check_seal(case, sealed, seconds)
    check_seal(case, work, seconds)
    temporary = case / ".sealed-pending"
    temporary.mkdir(mode=0o700, exist_ok=True)
    for filename in ("candidate.vstpreset", "init.vstpreset", "first.json"):
        atomic_bytes(temporary / filename, (work / filename).read_bytes())
        (temporary / filename).chmod(0o400)
    check_seal(case, temporary, seconds)
    os.rename(temporary, sealed)
    sealed.chmod(0o500)
    return check_seal(case, sealed, seconds)


def case_run(case, category, seconds, train_count, queue_status):
    case.mkdir(mode=0o700, parents=True, exist_ok=True)
    result = case / "results/evaluation.json"
    if result.is_file():
        return check_seal(case, case / "sealed", seconds)
    public, work = case / "public", case / "work"
    atomic_json(queue_status, status(case, {"state": "a_preparing", "pid": os.getpid()}))
    a_command(case, "prepare", category)
    seed_path = case / "search-config.json"
    if not seed_path.is_file():
        atomic_json(seed_path, {
            "seed": secrets.randbits(63), "required_seconds": seconds,
            "training_renders": train_count, "public_sha256": file_digest(public / "reference.wav"),
        })
    config = read_json(seed_path)
    if config["public_sha256"] != file_digest(public / "reference.wav"):
        raise RuntimeError("Public input changed after independent selection")
    if not (case / "sealed").exists() and not (work / "first.json").exists():
        for attempt in (1, 2):
            try:
                running_worker(case, queue_status, seconds, train_count, config["seed"], attempt)
                break
            except (RuntimeError, TimeoutError):
                if (work / "first.json").exists():
                    break
                if attempt == 2:
                    raise
                atomic_json(queue_status, status(case, {
                    "state": "resuming_checkpoint", "pid": os.getpid(),
                }))
    seal = freeze(case, seconds)
    atomic_json(queue_status, status(case, {
        "state": "a_heldout_evaluating", "pid": os.getpid(),
        "target_trials": seal["target_trials"], "active_search_seconds": seal["active_search_seconds"],
        "first_sha256": seal["candidate_sha256"],
    }))
    a_command(case, "evaluate")
    evaluation = read_json(result)
    if evaluation["blind_until_first_sha256"] != seal["candidate_sha256"]:
        raise RuntimeError("Held-out evaluator did not confirm the sealed candidate")
    atomic_json(queue_status, status(case, {
        "state": "evaluated", "pid": os.getpid(),
        "target_trials": seal["target_trials"], "active_search_seconds": seal["active_search_seconds"],
    }))
    return seal


def deployment_hashes():
    files = [ROOT / "runner" / name for name in ("run.py", "broker.py", "policy.py")]
    for directory in ("shared", "a", "b"):
        files.extend(sorted((ROOT / directory).glob("*.py")))
    files.append(ROOT / "shared/init.native")
    vendor_files = [
        PLUGIN / "Contents/MacOS/MiniFreak V",
        PLUGIN / "Contents/Info.plist",
        VENDOR / "MiniFreak V/resources/libminifreakvProcessor.dylib",
    ]
    return {
        **{str(path.relative_to(ROOT)): file_digest(path) for path in files},
        **{str(path): file_digest(path) for path in vendor_files},
    }


def write_plist():
    document = {
        "Label": LABEL, "RunAtLoad": True, "KeepAlive": False, "WorkingDirectory": "/",
        "ProgramArguments": ["/usr/bin/caffeinate", "-i", str(PYTHON), "-I", "-B", "-u",
                             str(ROOT / "runner/run.py"), "production"],
        "ProcessType": "Standard",
        "StandardOutPath": "/Users/elsholtzia/Library/Logs/MiniFreak/local.minifreak.blind-factory.out.log",
        "StandardErrorPath": "/Users/elsholtzia/Library/Logs/MiniFreak/local.minifreak.blind-factory.err.log",
        "EnvironmentVariables": {
            "LC_ALL": "C", "PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        },
    }
    plist = ROOT / "runner/production.plist"
    atomic_bytes(plist, plistlib.dumps(document))
    atomic_json(ROOT / "runner/deployment.json", {
        "files": deployment_hashes(), "launch_plist_sha256": file_digest(plist),
        "python": str(PYTHON.resolve()),
    })


def main():
    os.umask(0o077)
    mode = sys.argv[1]
    if mode == "configure":
        write_plist()
        return
    if mode not in {"pilots", "production"}:
        raise ValueError("Unknown run mode")
    lock_file = (ROOT / "runner/run.lock").open("a")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("An orchestration process is already active") from None
    queue_status = ROOT / "runner" / f"{mode}-status.json"
    seconds = SECONDS if mode == "production" else PILOT_SECONDS
    train_count = TRAIN_COUNT if mode == "production" else PILOT_TRAIN_COUNT
    cases = []
    if mode == "pilots":
        cases = [(ROOT / f"pilot-{index:02d}", role) for index, role in enumerate(PILOTS, 1)]
    else:
        frozen = read_json(ROOT / "runner/deployment.json")
        config_path = ROOT / "runner/production.plist"
        if (frozen["files"] != deployment_hashes()
            or frozen["launch_plist_sha256"] != file_digest(config_path)
            or frozen["python"] != str(PYTHON.resolve())):
            raise RuntimeError("Deployed sources or host changed after configuration")
        pilots = [ROOT / f"pilot-{index:02d}" for index in range(1, 3)]
        for case in pilots:
            check_seal(case, case / "sealed", PILOT_SECONDS)
            if not read_json(case / "results/evaluation.json")["editable_vst3_reload_passed"]:
                raise RuntimeError("A pilot did not pass the editable preset reload")
        plan = ROOT / "production/plan.json"
        plan.parent.mkdir(mode=0o700, exist_ok=True)
        if not plan.is_file():
            roles = list(ROLES * 2)
            secrets.SystemRandom().shuffle(roles)
            atomic_json(plan, roles)
        roles = read_json(plan)
        if sorted(roles) != sorted(ROLES * 2):
            raise RuntimeError("Resumed plan does not have eight balanced roles")
        cases = [(plan.parent / f"case-{index:02d}", role) for index, role in enumerate(roles, 1)]
    completed = []
    try:
        for case, role in cases:
            seal = case_run(case, role, seconds, train_count, queue_status)
            completed.append({
                "case": case.name, "active_search_seconds": seal["active_search_seconds"],
                "target_trials": seal["target_trials"], "target_scored": seal["target_scored"],
            })
    except Exception as error:
        atomic_json(queue_status, {
            "state": "failed", "case": case.name, "updated_utc": utc(), "pid": os.getpid(),
            "completed": completed, "failure_type": type(error).__name__,
        })
        raise
    total = sum(row["active_search_seconds"] for row in completed)
    atomic_json(queue_status, {
        "state": "complete", "updated_utc": utc(), "pid": os.getpid(),
        "completed": completed, "total_active_search_seconds": total,
    })
    if mode == "production":
        atomic_json(ROOT / "production/summary.json", {
            "case_count": len(completed), "required_role_counts": dict.fromkeys(ROLES, 2),
            "total_active_search_seconds": total,
            "objective_reports": [f"{case.name}/results/evaluation.json" for case, _ in cases],
            "audition_pending": True,
        })


if __name__ == "__main__":
    main()
