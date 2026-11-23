from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
LEDGER_SCHEMA = "local-learning-ledger/v1"
STATUS_SCHEMA = "local-learning-status/v1"
PRESET_SCHEMA = "local-benchmark-preset/v1"
RECEIPT_SCHEMA = "local-learning-execution/v1"
OUTCOMES = ("pending", "running", "accepted", "rejected", "blocked")
SLUG = re.compile(r"[a-z0-9][a-z0-9_.-]{0,95}\Z")
SANDBOX = Path("/usr/bin/sandbox-exec")
NATIVE_RENDER_LABELS = (
    "com.elsholtzia.neural-artist-preset-study",
    "local.music-learning.minifreak-resume",
    "local.music-learning.minifreak-g7",
    "local.minifreak.continuous-blind.20261122t023035z",
)
SANDBOX_PROFILE = """(version 1)
(allow default)
(deny network*)
(deny file-write*)
(allow file-write* (subpath (param "WORK_DIR")) (literal "/dev/null"))
(deny file-write* (literal (param "REQUEST")) (literal (param "RECEIPT")))
"""

Json = dict[str, Any]


def encode(data: Any) -> bytes:
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()


def read_json(path: Path) -> Json:
    with path.open(encoding="utf-8") as stream:
        data = json.load(stream)
    if isinstance(data, dict):
        return data
    raise ValueError(f"Expected a JSON object: {path}")


def sync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write(path: Path, data: Json) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".checkpoint-", delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(encode(data) + b"\n")
            file.flush()
            os.fsync(file.fileno())
            file.close()
            os.replace(temporary, path)
            sync_dir(path.parent)
        finally:
            temporary.unlink(missing_ok=True)


@contextmanager
def lock(path: Path, *, wait: bool = True) -> Iterator[int | None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            yield None
        else:
            # An evaluator inherits the worker lock. Closing our copy preserves that lock
            # if the scheduler dies while the evaluator is still running.
            yield file.fileno()


def finite_number(value: Any, name: str) -> int | float:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite number")
    try:
        if math.isfinite(value):
            return value
    except OverflowError:
        pass
    raise ValueError(f"{name} must be a finite number")


def validate_request(request: Json) -> None:
    for key in ("id", "project", "benchmark"):
        if not isinstance(request.get(key), str) or not SLUG.fullmatch(request[key]):
            raise ValueError(f"{key} must be a lowercase slug")
    for key in ("candidate", "baseline", "input", "evaluation"):
        if not isinstance(request.get(key), dict) or not request[key]:
            raise ValueError(f"{key} must be a nonempty object")
    evaluation = request["evaluation"]
    for key in ("evaluator_id", "holdout_id"):
        if not isinstance(evaluation.get(key), str) or not evaluation[key].strip():
            raise ValueError(f"evaluation.{key} must identify a frozen version")
    for key in ("holdout_groups", "development_groups"):
        if key not in evaluation:
            continue
        groups = evaluation[key]
        if (
            not isinstance(groups, list) or not groups
            or any(not isinstance(group, str) or not group.strip() for group in groups)
            or len(groups) != len(set(groups))
        ):
            raise ValueError(f"evaluation.{key} must list distinct source group IDs")
    if finite_number(evaluation.get("min_gain"), "evaluation.min_gain") <= 0:
        raise ValueError("evaluation.min_gain must be positive")
    metrics = evaluation.get("no_regression")
    if (
        not isinstance(metrics, list)
        or any(not isinstance(name, str) or not name.strip() for name in metrics)
        or len(set(metrics)) != len(metrics)
    ):
        raise ValueError("evaluation.no_regression must list distinct metric names")
    command = request.get("command")
    if (
        not isinstance(command, list)
        or not command
        or any(not isinstance(arg, str) or "\0" in arg for arg in command)
        or not Path(command[0]).is_absolute()
    ):
        raise ValueError("command must be an argument list with an absolute executable")
    if finite_number(request.get("timeout_seconds", 1800), "timeout_seconds") <= 0:
        raise ValueError("timeout_seconds must be positive")
    if request.get("preset_kind") not in (None, "benchmark"):
        raise ValueError("preset_kind must be benchmark when supplied")
    encode(request)


def fingerprint(request: Json) -> str:
    keys = ("project", "benchmark", "baseline", "candidate", "input", "evaluation")
    identity = {key: request[key] for key in keys}
    evaluation = dict(identity["evaluation"])
    evaluation["no_regression"] = sorted(evaluation["no_regression"])
    for key in ("holdout_groups", "development_groups"):
        if key in evaluation:
            evaluation[key] = sorted(evaluation[key])
    identity["evaluation"] = evaluation
    return hashlib.sha256(encode(identity)).hexdigest()


def stream_key(record: Json) -> str:
    return f"{record['project']}/{record['benchmark']}"


def read_ledger(state: Path) -> Json:
    try:
        ledger = read_json(state / "ledger.json")
    except FileNotFoundError:
        return {
            "schema": LEDGER_SCHEMA,
            "updated_at": time.time(),
            "jobs": {},
            "holdouts": {},
            "active_presets": {},
        }
    if ledger.get("schema") != LEDGER_SCHEMA:
        raise ValueError("Unsupported local learning ledger schema")
    return ledger


def summarize(ledger: Json) -> Json:
    counts = dict.fromkeys(OUTCOMES, 0)
    streams: dict[str, Json] = {}
    last_job: Json | None = None
    records = sorted(
        (job["record"] for job in ledger["jobs"].values()),
        key=lambda record: (record["updated_at"], record["fingerprint"]),
    )
    for record in records:
        key = stream_key(record)
        if key not in streams:
            streams[key] = {
                "project": record["project"],
                "benchmark": record["benchmark"],
                "counts": dict.fromkeys(OUTCOMES, 0),
                "latest_job": None,
                "latest_evaluation": None,
                "active_preset": ledger["active_presets"].get(key),
            }
        stream = streams[key]
        outcome = record["outcome"]
        counts[outcome] += 1
        stream["counts"][outcome] += 1
        stream["latest_job"] = record
        if "gain" in record:
            stream["latest_evaluation"] = record
        if outcome != "pending":
            last_job = record
    status = "running" if counts["running"] else "queued" if counts["pending"] else "idle"
    return {
        "schema": STATUS_SCHEMA,
        "updated_at": ledger["updated_at"],
        "status": status,
        "counts": counts,
        "last_job": last_job,
        "streams": streams,
    }


def publish(state: Path, ledger: Json) -> None:
    summary = summarize(ledger)
    try:
        if read_json(state / "status.json") == summary:
            return
    except (FileNotFoundError, ValueError):
        pass
    atomic_write(state / "status.json", summary)


def checkpoint(state: Path, ledger: Json) -> None:
    ledger["updated_at"] = time.time()
    atomic_write(state / "ledger.json", ledger)
    publish(state, ledger)


def submit(state: Path, requests: list[Json]) -> list[Json]:
    for request in requests:
        validate_request(request)
    with lock(state / "ledger.lock"):
        ledger = read_ledger(state)
        submitted = []
        changed = False
        for request in requests:
            key = fingerprint(request)
            if key in ledger["jobs"]:
                submitted.append({"outcome": "duplicate", "fingerprint": key, "id": request["id"]})
                continue
            timestamp = time.time()
            record = {
                "id": request["id"],
                "project": request["project"],
                "benchmark": request["benchmark"],
                "fingerprint": key,
                "holdout_id": request["evaluation"]["holdout_id"],
                "outcome": "pending",
                "reason": "awaiting_evaluation",
                "submitted_at": timestamp,
                "updated_at": timestamp,
            }
            ledger["jobs"][key] = {"request": request, "record": record}
            submitted.append(record)
            changed = True
        if changed:
            checkpoint(state, ledger)
        return submitted


def transition(record: Json, outcome: str, reason: str, **details: Any) -> Json:
    record.update(outcome=outcome, reason=reason, updated_at=time.time(), **details)
    return record


def registered_groups(
    request: Json, registry: Json, *, check_current_input: bool = True,
) -> tuple[set[str], set[str]] | None:
    evaluation = request["evaluation"]
    known = registry.get(evaluation["holdout_id"])
    if known is not None:
        if known["request_sha256"] != hashlib.sha256(encode(request)).hexdigest():
            return None
        return set(known["groups"]), set(known.get("development_groups", []))
    groups = evaluation.get("holdout_groups")
    if not groups:
        return None
    development = set(evaluation.get("development_groups", []))
    standard_runner = str(ROOT / "experiments/run.py")
    if check_current_input and standard_runner in request["command"]:
        path = ROOT / "experiments/specs" / f"{request['project']}.json"
        try:
            spec = read_json(path)
            expected = {f"{spec['generator']}:{row['seed']}" for row in spec["holdout"]}
            expected_dev = {f"{spec['generator']}:{row['seed']}" for row in spec["development"]}
        except (OSError, ValueError, KeyError, TypeError):
            return None
        if hashlib.sha256(path.read_bytes()).hexdigest() != request["input"].get(
            "case_manifest_sha256"
        ) or set(groups) != expected or development != expected_dev:
            return None
    return set(groups), development


def local_resource_available(request: Json) -> bool:
    if not request.get("requires_native_render") and request["project"] not in (
        "score", "score-analysis"
    ):
        return True
    for label in NATIVE_RENDER_LABELS:
        target = f"gui/{os.getuid()}/{label}"
        try:
            status = subprocess.run(
                ["/bin/launchctl", "print", target],
                check=False,
                capture_output=True,
                text=True,
                timeout=4,
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
        if status.returncode == 0 and re.search(r"^\s*pid = [1-9]\d*\s*$", status.stdout, re.MULTILINE):
            return False
        if status.returncode != 0 and "Could not find service" not in status.stderr:
            return False
    return True


def next_job(
    state: Path, available: Callable[[Json], bool] | None = None
) -> tuple[Json, Json, bool] | Json | None:
    with lock(state / "ledger.lock"):
        ledger = read_ledger(state)
        for job in ledger["jobs"].values():
            if job["record"]["outcome"] == "running":
                return job["request"], job["record"], True
        if available is None and state.resolve() == ROOT / "state":
            available = local_resource_available
        pending = [
            job for job in ledger["jobs"].values()
            if job["record"]["outcome"] == "pending"
            and (available is None or available(job["request"]))
        ]
        if not pending:
            if not (state / "ledger.json").is_file():
                checkpoint(state, ledger)
            else:
                publish(state, ledger)
            return None

        job = min(pending, key=lambda entry: entry["record"]["submitted_at"])
        request, record = job["request"], job["record"]
        stream = stream_key(record)
        holdouts = ledger["holdouts"].setdefault(stream, {})
        active = ledger["active_presets"].get(stream)
        strict_groups = state.resolve() == ROOT / "state"
        registry = read_json(ROOT / "experiments/sealed-holdout-groups.json") if strict_groups else {}
        registered = registered_groups(request, registry)
        groups, development = registered if registered is not None else (set(), set())
        used: set[str] = set()
        for consumed in holdouts.values():
            previous = ledger["jobs"][consumed]
            record_groups = previous["record"].get("sealed_source_groups")
            if record_groups is not None:
                used.update(record_groups)
                used.update(previous["record"].get("development_source_groups", []))
                continue
            earlier = registered_groups(
                previous["request"], registry, check_current_input=False,
            )
            if earlier is not None:
                used.update(earlier[0])
                used.update(earlier[1])
        if active is not None and encode(request["baseline"]) != encode(active["candidate"]):
            transition(record, "blocked", "baseline_superseded")
        elif record["holdout_id"] in holdouts:
            transition(record, "blocked", "holdout_already_consumed")
        elif strict_groups and registered is None:
            transition(record, "blocked", "holdout_source_groups_unregistered")
        elif groups & (used | development):
            transition(record, "blocked", "holdout_source_groups_reused")
        elif not SANDBOX.is_file():
            transition(record, "blocked", "local_sandbox_unavailable")
        elif not os.access(request["command"][0], os.X_OK):
            transition(record, "blocked", "evaluator_unavailable")
        else:
            holdouts[record["holdout_id"]] = record["fingerprint"]
            if registered is not None:
                record["sealed_source_groups"] = sorted(groups)
                record["development_source_groups"] = sorted(development)
            transition(record, "running", "evaluating_sealed_holdout", started_at=time.time())
        checkpoint(state, ledger)
        if record["outcome"] == "running":
            return request, record, False
        return record


def evaluator_env(work: Path) -> dict[str, str]:
    return {
        "HOME": str(work),
        "TMPDIR": str(work),
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
        "LANG": "en_US.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
    }


def execute_adapter(request: Json, work: Path, lock_fd: int) -> Json:
    request_path = work / "request.json"
    argv = [
        str(SANDBOX),
        "-D", f"WORK_DIR={work}",
        "-D", f"REQUEST={request_path}",
        "-D", f"RECEIPT={work / 'receipt.json'}",
        "-p", SANDBOX_PROFILE,
        *request["command"],
        str(request_path),
    ]
    report_path = work / "stdout.json"
    with (
        report_path.open("wb") as stdout,
        (work / "stderr.log").open("wb") as stderr,
        subprocess.Popen(
            argv,
            cwd=work,
            env=evaluator_env(work),
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            pass_fds=(lock_fd,),
            start_new_session=True,
        ) as process,
    ):
        try:
            returncode = process.wait(timeout=request.get("timeout_seconds", 1800))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            return {"outcome": "blocked", "reason": "evaluator_timeout"}
    if returncode:
        return {"outcome": "blocked", "reason": "evaluator_failed", "returncode": returncode}
    return read_json(report_path)


def request_digest(request: Json) -> str:
    return hashlib.sha256(encode(request)).hexdigest()


def evaluate_and_record(work: Path, lock_fd: int) -> int:
    request = read_json(work / "request.json")
    try:
        report = execute_adapter(request, work, lock_fd)
        encode(report)
    except (OSError, ValueError) as error:
        report = {"outcome": "blocked", "reason": "invalid_evaluator_report", "detail": str(error)}
    atomic_write(work / "receipt.json", {
        "schema": RECEIPT_SCHEMA,
        "request_sha256": request_digest(request),
        "report": report,
    })
    return 0


def read_receipt(request: Json, work: Path) -> Json:
    receipt = read_json(work / "receipt.json")
    if (
        receipt.get("schema") != RECEIPT_SCHEMA
        or receipt.get("request_sha256") != request_digest(request)
        or not isinstance(receipt.get("report"), dict)
    ):
        raise ValueError("Evaluation receipt does not match the frozen request")
    return receipt["report"]


def run_adapter(request: Json, work: Path, lock_fd: int) -> Json:
    work.mkdir(parents=True, exist_ok=True)
    atomic_write(work / "request.json", request)
    with (work / "worker.log").open("wb") as stderr:
        result = subprocess.run(
            [sys.executable, str(ROOT / "learning.py"), "_evaluator", str(work), str(lock_fd)],
            cwd=work,
            env=evaluator_env(work),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=stderr,
            pass_fds=(lock_fd,),
            start_new_session=True,
            check=False,
        )
    if result.returncode and not (work / "receipt.json").is_file():
        return {"outcome": "blocked", "reason": "evaluator_worker_failed",
                "returncode": result.returncode}
    return read_receipt(request, work)


def checked_metrics(report: Json, field: str, required: list[str]) -> Json:
    metrics = report.get(field)
    if not isinstance(metrics, dict) or any(key not in metrics for key in required):
        raise ValueError(f"{field} missing required guardrail metrics")
    return {key: finite_number(value, f"{field}.{key}") for key, value in metrics.items()}


def verified_preset(request: Json, report: Json, work: Path) -> Json:
    name = report.get("artifact")
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError("Evaluator must return a relative benchmark artifact")
    path = (work / name).resolve()
    if not path.is_relative_to(work) or path.suffix != ".json" or not path.is_file():
        raise ValueError("Benchmark artifact must be a JSON file inside the job directory")
    preset = read_json(path)
    if preset.get("schema") != PRESET_SCHEMA:
        raise ValueError("Unsupported benchmark preset schema")
    for field in ("project", "benchmark", "candidate"):
        if encode(preset.get(field)) != encode(request[field]):
            raise ValueError(f"Benchmark preset {field} does not match the frozen request")
    encode(preset)
    return preset


def decide(request: Json, report: Json, work: Path) -> tuple[Json, Json | None]:
    if report.get("outcome") == "blocked":
        reason = report.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Blocked evaluation must include its reason")
        result: Json = {"outcome": "blocked", "reason": reason}
        for key in ("detail", "returncode"):
            if key in report:
                result[key] = report[key]
        encode(result)
        return result, None
    if report.get("outcome") != "evaluated":
        raise ValueError("Evaluator outcome must be evaluated or blocked")
    baseline = finite_number(report.get("baseline_score"), "baseline_score")
    candidate = finite_number(report.get("candidate_score"), "candidate_score")
    evaluation = request["evaluation"]
    guards = evaluation["no_regression"]
    baseline_metrics = checked_metrics(report, "baseline_metrics", guards)
    candidate_metrics = checked_metrics(report, "candidate_metrics", guards)
    gain = Decimal(str(candidate)) - Decimal(str(baseline))
    result = {
        "outcome": "rejected",
        "baseline_score": baseline,
        "candidate_score": candidate,
        "baseline_metrics": baseline_metrics,
        "candidate_metrics": candidate_metrics,
        "gain": finite_number(float(gain), "gain"),
    }
    regressions = sorted(key for key in guards if candidate_metrics[key] < baseline_metrics[key])
    if regressions:
        return dict(result, reason="guardrail_regression", regressions=regressions), None
    if gain < Decimal(str(evaluation["min_gain"])):
        return dict(result, reason="validation_gain_below_threshold"), None
    if request.get("preset_kind") != "benchmark":
        return dict(result, reason="promotion_not_allowed"), None
    try:
        preset = verified_preset(request, report, work)
    except (OSError, ValueError) as error:
        return dict(result, reason="invalid_benchmark_preset", detail=str(error)), None
    return dict(result, outcome="accepted", reason="validation_passed"), preset


def run_once(state: Path, available: Callable[[Json], bool] | None = None) -> Json:
    with lock(state / "worker.lock", wait=False) as lock_fd:
        if lock_fd is None:
            return {"outcome": "busy"}
        job = next_job(state, available)
        if job is None:
            return {"outcome": "idle"}
        if isinstance(job, dict):
            return job
        request, record, recovering = job
        key = record["fingerprint"]
        work = (state / "work" / key).resolve()
        try:
            if recovering:
                try:
                    report = read_receipt(request, work)
                except FileNotFoundError:
                    report = {"outcome": "blocked", "reason": "interrupted_holdout_consumed"}
            else:
                report = run_adapter(request, work, lock_fd)
            result, preset = decide(request, report, work)
        except (OSError, ValueError) as error:
            result = {"outcome": "blocked", "reason": "invalid_or_unavailable_evaluation"}
            result["detail"] = str(error)
            preset = None
        with lock(state / "ledger.lock"):
            ledger = read_ledger(state)
            if preset is not None:
                path = state / "presets" / f"{key}.json"
                atomic_write(path, preset)
                result["artifact"] = str(path)
                ledger["active_presets"][stream_key(record)] = {
                    "fingerprint": key,
                    "candidate": request["candidate"],
                    "artifact": str(path),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            finished = ledger["jobs"][key]["record"]
            transition(finished, work_dir=str(work), **result)
            checkpoint(state, ledger)
            return finished


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] == "_evaluator":
        return evaluate_and_record(Path(sys.argv[2]), int(sys.argv[3]))
    parser = argparse.ArgumentParser(description="Run one frozen local benchmark at a time")
    parser.add_argument("--state-dir", type=Path, default=ROOT / "state")
    subparsers = parser.add_subparsers(dest="command", required=True)
    submission = subparsers.add_parser("submit")
    submission.add_argument("path", nargs="+", type=Path)
    subparsers.add_parser("run")
    subparsers.add_parser("status")
    args = parser.parse_args()
    state = args.state_dir.resolve()
    output: Json | list[Json]
    try:
        if args.command == "submit":
            output = submit(state, [read_json(path) for path in args.path])
        elif args.command == "run":
            output = run_once(state)
        else:
            output = summarize(read_ledger(state))
        print(encode(output).decode())
    except (OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
