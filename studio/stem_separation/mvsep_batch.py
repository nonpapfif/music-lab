from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import requests
import soundfile as sf

from . import runtime
from .runtime import keep_awake_until_exit, module_command, now, output_path_key
from .separation_model_worker import file_sha256

BASE = Path()
KEY_FILE: Path | None = None
DEFAULT_KEY_FILE = Path.home() / ".config/secrets/MVSEP_API_TOKEN"
PLAN_FILE = Path()
STATE = Path()
API = "https://mvsep.com/api"
WORKER_LOCK_FD = "_STEM_SEPARATION_MVSEP_LOCK_FD"
shutil = runtime.shutil


def save(state: dict) -> None:
    state["updated_at"] = now()
    temporary = STATE.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n")
    temporary.replace(STATE)


def log(event: str, **fields: object) -> None:
    print(json.dumps({"time": now(), "event": event, **fields}), flush=True)


def get(session: requests.Session, url: str, params: dict | None = None) -> requests.Response:
    for attempt in range(5):
        try:
            response = session.get(url, params=params, timeout=(20, 120), stream=True)
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 4:
                raise RuntimeError("GET failed after five attempts") from None
            time.sleep(60)
            continue
        if response.status_code in {429, 500, 502, 503, 504} and attempt < 4:
            response.close()
            time.sleep(60)
            continue
        if response.status_code != 200:
            code = response.status_code
            response.close()
            raise RuntimeError(f"GET returned HTTP {code}")
        return response
    raise RuntimeError("GET did not complete")


def get_json(session: requests.Session, path: str, params: dict | None = None) -> dict:
    with get(session, API + path, params) as response:
        try:
            return response.json()
        except ValueError:
            raise RuntimeError("API returned invalid JSON") from None


def audio_record(path: Path) -> dict:
    info = sf.info(path)
    if info.channels != 2 or info.samplerate != 44100 or info.duration > 600:
        raise RuntimeError(f"Unexpected audio format: {path.name}")
    peak = 0.0
    frames = 0
    for block in sf.blocks(path, blocksize=441000, dtype="float32", always_2d=True):
        if not np.isfinite(block).all():
            raise RuntimeError(f"Non-finite audio: {path.name}")
        peak = max(peak, float(np.max(np.abs(block))))
        frames += len(block)
    if frames != info.frames or frames == 0:
        raise RuntimeError(f"Incomplete audio: {path.name}")
    return {
        "path": str(path),
        "frames": info.frames,
        "sample_rate": info.samplerate,
        "channels": info.channels,
        "duration_seconds": info.duration,
        "format": info.format,
        "subtype": info.subtype,
        "peak": peak,
        "sha256": file_sha256(path),
    }


def request_sha256(job: dict, track: dict) -> str:
    identity = {
        "song": job["song"],
        "stem": job["stem"],
        "settings": job["settings"],
        "selected_outputs": job.get("selected_outputs"),
        "input_sha256": track["sha256"],
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def download_target(folder: Path, job: dict, kind: str, residuals: bool) -> Path | None:
    selected = job.get("selected_outputs")
    if selected is not None:
        return folder / f"{kind}.flac" if kind in selected else None
    if kind == job["stem"]:
        return folder / f"{kind}.flac"
    if residuals:
        return folder / "removed" / f"{job['stem']}_{kind}.flac"
    return None


def check_download_targets(state: dict) -> None:
    claimed: dict[str, set[str]] = {}
    residual_jobs: dict[str, list[tuple[Path, str]]] = {}
    for job in state["jobs"]:
        song, stem = job["song"], job["stem"]
        folder = BASE / song
        selected = job.get("selected_outputs")
        for kind in selected if selected is not None else [stem]:
            if kind != kind.strip("-"):
                continue
            target = download_target(folder, job, kind, state["download_residuals"])
            if target is not None:
                parent, name = output_path_key(target)
                names = claimed.setdefault(parent, set())
                if name in names:
                    raise RuntimeError(f"MVSep output collision: {target}")
                names.add(name)
        if selected is None and state["download_residuals"]:
            removed = folder / "removed"
            parent, _ = output_path_key(removed / f"{stem}_")
            residual_jobs.setdefault(parent, []).append((removed, stem))
    for parent, jobs in residual_jobs.items():
        # The provider supplies residual labels after submission. Check whether two
        # prefixes can produce the same filename using valid normalized labels.
        ordered = sorted(jobs, key=lambda item: len(item[1]))
        for index, (removed, stem) in enumerate(ordered):
            prefix = stem + "_"
            for name in sorted(claimed.get(parent, ())):
                if name.startswith(prefix):
                    kind = name[len(prefix) :].removesuffix(".flac")
                    if kind and kind != stem and kind == kind.strip("-"):
                        raise RuntimeError(f"MVSep residual output collision: {removed / name}")
            for other_folder, other in ordered[index + 1 :]:
                other_prefix = other + "_"
                remainder = other_prefix.removeprefix(prefix)
                if remainder == other_prefix or remainder.startswith("-"):
                    continue
                kind = next(
                    label
                    for label in ("other", "residual", "remainder")
                    if label != other and remainder + label != stem
                )
                target = other_folder / f"{other_prefix}{kind}.flac"
                raise RuntimeError(f"MVSep residual output collision: {target}")


def prepare() -> None:
    BASE.mkdir(parents=True, exist_ok=True)
    if STATE.exists():
        raise RuntimeError("State already exists; use launch to resume it")
    plan = json.loads(PLAN_FILE.read_text())
    if not plan.get("tracks") or not plan.get("jobs"):
        raise RuntimeError("Plan must contain tracks and jobs")
    state = {
        "status": "prepared",
        "created_at": now(),
        "plan_sha256": file_sha256(PLAN_FILE),
        "poll_seconds": 60,
        "automatic_notifications": False,
        "tracks": {},
        "jobs": [],
        "download_residuals": plan.get("download_residuals", True),
    }
    for song, supplied in plan["tracks"].items():
        if not re.fullmatch(r"[A-Za-z0-9_-]+", song):
            raise RuntimeError("Song identifiers must be safe folder names")
        path = Path(supplied["path"]).expanduser()
        if not path.is_absolute():
            path = PLAN_FILE.parent / path
        path = path.resolve()
        record = audio_record(path)
        if supplied.get("sha256", record["sha256"]) != record["sha256"]:
            raise RuntimeError(f"Prepared input has changed: {song}")
        if any((BASE / song).rglob("*.flac")):
            raise RuntimeError(f"Existing FLAC files lack a saved batch identity: {song}")
        if record["frames"] <= 0 or record["peak"] >= 1 or path.stat().st_size > 100_000_000:
            raise RuntimeError(f"Input exceeds limits or is empty: {song}")
        if record["format"] not in {"FLAC", "WAV", "WAVEX"}:
            raise RuntimeError("Prepared input must be lossless WAV or FLAC")
        record["provenance"] = {key: value for key, value in supplied.items() if key != "path"}
        state["tracks"][song] = record
        (BASE / song).mkdir(exist_ok=True)
    seen = set()
    for item in plan["jobs"]:
        song, stem, settings = item["song"], item["stem"], item["settings"]
        if song not in state["tracks"] or not re.fullmatch(r"[a-z0-9_-]+", stem):
            raise RuntimeError("Job has an unknown song or invalid target stem")
        if (song, stem) in seen:
            raise RuntimeError("Duplicate song and target stem in plan")
        seen.add((song, stem))
        if type(settings.get("sep_type")) is not int:
            raise RuntimeError("sep_type must be an explicit integer render_id")
        allowed = {"sep_type", "output_format", "is_demo", "add_opt1", "add_opt2", "add_opt3"}
        if set(settings) - allowed:
            raise RuntimeError("Unknown request field in job settings")
        if settings.get("output_format") != 2 or settings.get("is_demo") != 0:
            raise RuntimeError("This worker requires FLAC 16-bit and is_demo=0")
        job = {
            "song": song,
            "stem": stem,
            "stage": item.get("stage"),
            "status": "pending",
            "settings": settings,
        }
        if "selected_outputs" in item:
            selected = item["selected_outputs"]
            if (
                not isinstance(selected, list)
                or not selected
                or stem not in selected
                or any(
                    not isinstance(s, str)
                    or not re.fullmatch(r"[a-z0-9_-]+", s)
                    or s != s.strip("-")
                    for s in selected
                )
                or len(set(selected)) != len(selected)
            ):
                raise RuntimeError("Invalid selected output stems")
            job["selected_outputs"] = selected
        job["request_sha256"] = request_sha256(job, state["tracks"][song])
        state["jobs"].append(job)
    check_download_targets(state)
    save(state)
    log("prepared", jobs=len(state["jobs"]))


def can_submit(state: dict, max_paid_jobs: int) -> bool:
    used = sum(
        bool(
            job.get("submission_started_at")
            or job.get("hash")
            or job["status"] in {"submitting", "rejected", "downloaded"}
        )
        for job in state.get("jobs", [])
    )
    return used < max_paid_jobs


def finalize_downloaded(state: dict) -> bool:
    jobs = state.get("jobs", [])
    if state.get("status") == "complete" or not jobs:
        return False
    for job in jobs:
        if job["status"] != "downloaded" or not job.get("outputs"):
            return False
        verify_saved_request(job, state)
        track = state["tracks"][job["song"]]
        selected = job.get("selected_outputs", [job["stem"]])
        saved = {item["stem"]: item for item in job["outputs"]}
        if not set(selected) <= saved.keys():
            return False
        for item in job["outputs"]:
            if item["stem"] in selected or Path(item["path"]).exists():
                validate_output(Path(item["path"]), track, item.get("sha256"))
    state.update({"status": "complete", "worker_pid": None})
    state["completed_at"] = now()
    save(state)
    log("complete", jobs=len(jobs))
    return True


def can_run(state: dict, max_paid_jobs: int) -> bool:
    jobs = state.get("jobs", [])
    return any(job.get("hash") and job["status"] != "downloaded" for job in jobs) or (
        can_submit(state, max_paid_jobs) and any(job["status"] == "pending" for job in jobs)
    )


def submit(
    session: requests.Session, token: str, state: dict, job: dict, max_paid_jobs: int = 0
) -> None:
    if job["status"] == "submitting" or job.get("submission_started_at"):
        raise RuntimeError("Submission outcome is uncertain; inspect account history")
    if job["status"] != "pending" or job.get("hash") or not can_submit(state, max_paid_jobs):
        raise RuntimeError("No paid MVSep job authorized for submission")
    track = state["tracks"][job["song"]]
    if not track.get("sha256") or job.get("request_sha256") != request_sha256(job, track):
        raise RuntimeError("Saved API request lacks matching input and settings identity")
    source = Path(track["path"])
    try:
        with source.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != track["sha256"]:
                raise RuntimeError("Prepared input has changed; no submission made")
            handle.seek(0)
            account = get_json(session, "/app/user", {"api_token": token})
            if account.get("success") is not True:
                raise RuntimeError("Account authentication failed")
            if account.get("data", {}).get("current_queue"):
                raise RuntimeError("Another job is active on this account; no new submission made")
            job.update({"status": "submitting", "submission_started_at": now()})
            save(state)
            response = session.post(
                API + "/separation/create",
                data={"api_token": token, **job["settings"]},
                files={"audiofile": (source.name, handle, "audio/flac")},
                timeout=(20, 240),
            )
        result = response.json()
    except (requests.RequestException, ValueError):
        raise RuntimeError("Submission response uncertain; resubmission disabled") from None
    if result.get("success") is not True:
        data = result.get("data", {})
        message = data.get("message") if isinstance(data, dict) else None
        message = message or result.get("message") or result.get("error") or "Job rejected"
        safe_response = json.loads(json.dumps(result).replace(token, "[REDACTED]"))
        job.update(
            {
                "status": "rejected",
                "error": str(message).replace(token, "[REDACTED]"),
                "response_status": response.status_code,
                "rejection_response": safe_response,
            }
        )
        save(state)
        raise RuntimeError(job["error"])
    job.update({"hash": result["data"]["hash"], "status": "submitted", "submitted_at": now()})
    save(state)
    log("submitted", song=job["song"], stem=job["stem"], hash=job["hash"])


def validate_output(path: Path, expected: dict, digest: str | None = None) -> dict:
    if path.is_symlink():
        raise RuntimeError(f"Output is not a regular FLAC file: {path.name}")
    record = audio_record(path)
    if abs(record["frames"] - expected["frames"]) > 441:
        raise RuntimeError("Output duration does not match input")
    if record["format"] != "FLAC" or record["subtype"] != "PCM_16":
        raise RuntimeError("Output is not lossless FLAC PCM 16-bit")
    if record["peak"] == 0:
        raise RuntimeError("Output is silent")
    if digest is not None and record["sha256"] != digest:
        raise RuntimeError("Output content differs from its saved batch record")
    return record


def download(session: requests.Session, state: dict, job: dict, result: dict) -> None:
    folder = BASE / job["song"]
    metadata = folder / "metadata"
    metadata.mkdir(exist_ok=True)
    (metadata / f"{job['stem']}.json").write_text(json.dumps(result, indent=2) + "\n")
    outputs = {}
    saved = {item["stem"]: item for item in job.get("outputs", [])}
    for item in result["data"]["files"]:
        original_kind = item["type"]
        kind = re.sub(r"[^a-z0-9_-]+", "-", original_kind.lower()).strip("-")
        if not kind or not re.fullmatch(r"[a-z0-9_-]+", kind):
            raise RuntimeError("Unsafe output stem name")
        target = download_target(folder, job, kind, state.get("download_residuals", True))
        if target is None:
            continue
        if target.parent != folder:
            target.parent.mkdir(exist_ok=True)
        if kind in outputs:
            raise RuntimeError("Result contains duplicate output stems")
        previous = saved.get(kind, {})
        if target.exists() or target.is_symlink():
            record = validate_output(target, state["tracks"][job["song"]], previous.get("sha256"))
            if not previous.get("sha256"):
                raise RuntimeError("Existing FLAC lacks a saved API output identity")
        else:
            with tempfile.TemporaryDirectory(prefix=".download-", dir=target.parent) as staging:
                temporary = Path(staging) / target.name
                try:
                    with get(session, item["url"]) as response, temporary.open("xb") as handle:
                        for chunk in response.iter_content(1024 * 1024):
                            handle.write(chunk)
                    record = validate_output(temporary, state["tracks"][job["song"]])
                    record.update(path=str(target), stem=kind, original_stem_label=original_kind)
                    saved[kind] = record
                    job["outputs"] = list(saved.values())
                    save(state)
                    temporary.replace(target)
                except requests.RequestException:
                    raise RuntimeError("Download interrupted; saved job can be resumed") from None
        record.update(stem=kind, original_stem_label=original_kind)
        outputs[kind] = record
    if job["stem"] not in outputs:
        raise RuntimeError("Requested target stem is missing from result")
    if set(job.get("selected_outputs", [])) - outputs.keys():
        raise RuntimeError("Selected output stems are missing from result")
    job.update(
        {
            "status": "downloaded",
            "downloaded_at": now(),
            "outputs": list(outputs.values()),
            "listening_review": "not_performed",
        }
    )
    save(state)
    log("downloaded", song=job["song"], stem=job["stem"])


def read_token() -> str:
    token = os.environ.get("MVSEP_API_TOKEN", "").strip()
    if not token and KEY_FILE is not None:
        token = KEY_FILE.read_text().strip()
    if not token:
        raise RuntimeError("Set MVSEP_API_TOKEN or provide a non-empty central key file")
    return token


def verify_saved_request(job: dict, state: dict) -> None:
    track = state.get("tracks", {}).get(job.get("song"), {})
    if (
        not track.get("sha256")
        or not isinstance(job.get("settings"), dict)
        or not job.get("request_sha256")
        or job["request_sha256"] != request_sha256(job, track)
    ):
        raise RuntimeError("Saved API job lacks matching input and settings identity")


def run(max_paid_jobs: int = 0, *, inherited_lock: int | None = None) -> None:
    lock_path = BASE / "worker.lock"
    if inherited_lock is not None:
        if inherited_lock <= 2:
            raise RuntimeError("Invalid inherited worker lock descriptor")
        if not os.path.samestat(os.fstat(inherited_lock), lock_path.stat()):
            raise RuntimeError("Inherited descriptor does not match the batch worker lock")
        os.set_inheritable(inherited_lock, False)
    with lock_path.open("a") if inherited_lock is None else os.fdopen(inherited_lock, "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("A batch worker is already running") from None
        state = json.loads(STATE.read_text())
        if state.get("status") == "complete" or finalize_downloaded(state):
            return
        if not can_run(state, max_paid_jobs):
            log("no_authorized_paid_jobs")
            return
        for job in state["jobs"]:
            if job.get("hash") and job["status"] != "downloaded":
                verify_saved_request(job, state)
        token = ""
        state.update({"status": "running", "worker_pid": os.getpid()})
        state.pop("error", None)
        save(state)
        try:
            token = read_token()
            session = requests.Session()
            session.headers["User-Agent"] = "MusicStemWorkflow/1.0"
            jobs = sorted(state["jobs"], key=lambda job: not bool(job.get("hash")))
            for job in jobs:
                if job["status"] == "downloaded":
                    continue
                if job["status"] in {"rejected", "failed"}:
                    raise RuntimeError("A job needs review before batch can resume")
                if not job.get("hash"):
                    if job["status"] != "submitting" and not can_submit(state, max_paid_jobs):
                        state.update({"status": "budget_blocked", "worker_pid": None})
                        save(state)
                        return
                    submit(session, token, state, job, max_paid_jobs)
                verify_saved_request(job, state)
                started = time.monotonic()
                previous = None
                while time.monotonic() - started < 12 * 3600:
                    result = get_json(session, "/separation/get", {"hash": job["hash"]})
                    status = result.get("status")
                    job["status"] = status
                    job["last_checked_at"] = now()
                    job["queue_position"] = result.get("data", {}).get("current_order")
                    save(state)
                    if status != previous:
                        log("status", song=job["song"], stem=job["stem"], status=status)
                        previous = status
                    if status == "done":
                        download(session, state, job, result)
                        break
                    if status not in {"waiting", "processing", "distributing", "merging"}:
                        raise RuntimeError(f"Job stopped with status {status}")
                    time.sleep(60)
                else:
                    raise RuntimeError("Job monitoring timed out; saved hash can be resumed")
            state.update({"status": "complete", "worker_pid": None})
            state["completed_at"] = now()
            save(state)
            log("complete", jobs=len(state["jobs"]))
        except Exception as error:  # noqa: BLE001 - persist sanitized worker failure
            message = str(error) if isinstance(error, RuntimeError) else type(error).__name__
            if token:
                message = message.replace(token, "[REDACTED]")
            state.update({"status": "stopped", "error": message, "worker_pid": None})
            save(state)
            log("stopped", message=message)
            raise SystemExit(1) from None


def launch(max_paid_jobs: int = 0) -> None:
    with (BASE / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log("already_running", message="A batch worker is already running")
            return
        state = json.loads(STATE.read_text())
        if state.get("status") == "complete":
            raise RuntimeError("Batch is already complete")
        if finalize_downloaded(state):
            return
        if not can_run(state, max_paid_jobs):
            log("no_authorized_paid_jobs")
            return
        for job in state["jobs"]:
            if job.get("hash") and job["status"] != "downloaded":
                verify_saved_request(job, state)
        # Keep the same open file description locked throughout the launch and worker run.
        with (BASE / "worker.log").open("ab", buffering=0) as output, ExitStack() as cleanup:
            child_lock_fd = lock.fileno()
            if child_lock_fd < 3:
                child_lock_fd = fcntl.fcntl(child_lock_fd, fcntl.F_DUPFD_CLOEXEC, 3)
                cleanup.callback(os.close, child_lock_fd)
            worker = subprocess.Popen(
                [
                    *module_command(sys.executable, "mvsep_batch", unbuffered=True),
                    "run",
                    "--work-dir",
                    str(BASE),
                    "--max-paid-jobs",
                    str(max_paid_jobs),
                ]
                + (["--key-file", str(KEY_FILE)] if KEY_FILE is not None else []),
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=output,
                cwd=BASE,
                env={**os.environ, WORKER_LOCK_FD: str(child_lock_fd)},
                start_new_session=True,
                pass_fds=(child_lock_fd,),
            )
        keep_awake_until_exit(worker.pid)
        (BASE / "worker.pid").write_text(str(worker.pid) + "\n")
        log("launched", pid=worker.pid)


def status() -> None:
    state = json.loads(STATE.read_text())
    completed = [job for job in state["jobs"] if job["status"] == "downloaded"]
    active = [
        {key: job.get(key) for key in ["song", "stem", "status", "queue_position"]}
        for job in state["jobs"]
        if job["status"] not in {"pending", "downloaded"}
    ]
    print(
        json.dumps(
            {
                "status": state["status"],
                "completed": len(completed),
                "total": len(state["jobs"]),
                "active": active,
                "updated_at": state.get("updated_at"),
                "error": state.get("error"),
            }
        )
    )


def mp3() -> None:
    state = json.loads(STATE.read_text())
    from .separation_orchestrator import make_verified_api_mp3

    for job in state["jobs"]:
        if job["status"] != "downloaded":
            continue
        for item in job["outputs"]:
            if item["stem"] not in job.get("selected_outputs", [job["stem"]]):
                continue
            source = Path(item["path"])
            target = make_verified_api_mp3(source, state, job, item)
            log("mp3", song=job["song"], stem=item["stem"], path=str(target))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "launch", "run", "status", "mp3"])
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--max-paid-jobs", type=int, default=0)
    args = parser.parse_args()
    if args.max_paid_jobs < 0:
        parser.error("--max-paid-jobs must be nonnegative")
    BASE = args.work_dir.expanduser().resolve()
    STATE = BASE / "state.json"
    if args.action == "prepare":
        if args.plan is None:
            parser.error("prepare requires --plan")
        PLAN_FILE = args.plan.expanduser().resolve()
    if args.action in {"launch", "run"}:
        KEY_FILE = args.key_file.expanduser().resolve() if args.key_file else DEFAULT_KEY_FILE
    try:
        if args.action == "run":
            inherited = os.environ.pop(WORKER_LOCK_FD, None)
            run(
                args.max_paid_jobs, inherited_lock=int(inherited) if inherited is not None else None
            )
        elif args.action == "launch":
            launch(args.max_paid_jobs)
        else:
            {"prepare": prepare, "status": status, "mp3": mp3}[args.action]()
    except Exception as error:  # noqa: BLE001 - sanitize CLI output
        message = str(error) if isinstance(error, RuntimeError) else "Local operation failed"
        log("error", type=type(error).__name__, message=message)
        raise SystemExit(1) from None
