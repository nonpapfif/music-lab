"""Run a fixed artist-preset queue sequentially under a macOS user LaunchAgent."""
import collections
import datetime as dt
import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

from progress_view import render
from result_view import render_result

HOME = Path(__file__).resolve().parent
STATE = HOME / "state"
AUDIO = Path("/Volumes/external/neural-preset-lab/artist-presets-2026-11-22")
VOLUME = Path("/Volumes/external")
WORKER = HOME / "worker.py"
QUEUE = HOME / "queue.json"
RECEIPTS = STATE / "receipts"
SERVICE = "com.elsholtzia.neural-artist-preset-study"
PYTHON = HOME / ".venv/bin/python"


def now():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def notify(message):
    script = (
        'on run argv\n'
        'display notification (item 1 of argv) with title "Neural Preset Lab"\n'
        'end run'
    )
    subprocess.run(["/usr/bin/osascript", "-e", script, message], check=False)


def pause_reason():
    if not VOLUME.is_mount() or not (AUDIO / "run-id").is_file():
        return "external volume or run identifier unavailable"
    if (AUDIO / "run-id").read_text() != (STATE / "run-id").read_text():
        return "external run identifier mismatch"
    if shutil.disk_usage(AUDIO).free < 5 * 1024**3:
        return "insufficient space on result volume"
    return ""


def paths(job):
    return sorted((AUDIO / job["family"] / job["id"]).glob("*/evidence.json"))


def previous_success(job):
    # Recover a finished worker if launchd stopped us before writing its receipt.
    for p in reversed(paths(job)):
        try:
            evidence = json.loads(p.read_text())
        except (ValueError, OSError):
            continue
        if evidence.get("status") == "complete":
            return p
    return None


def has_usable_ablation(path):
    baseline = json.loads(path.read_text())
    positions = baseline.get("positions", {})
    return all(positions.get(key, {}).get("status") == "complete"
               for key in ("P1", "P2", "P3", "P4", "P5")) and any(
        key != "cab" and item.get("status") in ("measured", "measured_weak")
        for key, item in baseline.get("ablations", {}).items()
    )


def summarize(queue, receipts, job=None, **fields):
    counts = collections.Counter(v["status"] for v in receipts.values())
    info = {
        "updated": now(), "service": SERVICE, "controller_pid": os.getpid(),
        "total": len(queue), "recorded": len(receipts), "counts": dict(counts),
        "current": job, **fields,
    }
    write(STATE / "progress.json", info)
    tmp = HOME / "Progress.tmp"
    tmp.write_text(render(queue, receipts, info))
    tmp.replace(HOME / "progress.md")


def record(job, status, **extra):
    item = {"id": job["id"], "name": job["name"], "plugin": job["plugin"],
            "status": status, "time": now(), **extra}
    write(RECEIPTS / (job["id"] + ".json"), item)
    with (STATE / "events.jsonl").open("a") as log:
        log.write(json.dumps(item, ensure_ascii=False) + "\n")
    return item


def run_job(queue, receipts, job, out, base_evidence=None):
    args = [str(PYTHON), str(WORKER), str(HOME / "jobs" / (job["id"] + ".json")), str(out)]
    phase = "rendering"
    if base_evidence:
        phase = "knob_study"
        args = [str(PYTHON), str(HOME / "knob_worker.py"),
                str(HOME / "jobs" / (job["id"] + ".json")), str(base_evidence), str(out)]
    with (out / "process.log").open("wb") as log:
        child = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=log,
                                 stderr=subprocess.STDOUT, cwd=HOME)
        summarize(queue, receipts, job, phase=phase, worker_pid=child.pid,
                  output=str(out), started=now())
        try:
            # Detect blocked authorization dialogs without imposing a run deadline.
            code = child.wait(timeout=1800)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
            return "failed", "worker timed out after 30 minutes; inspect authorization and logs"
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait()
    p = out / "evidence.json"
    if p.is_file():
        try:
            evidence = json.loads(p.read_text())
        except ValueError as exc:
            return "failed", str(exc)
        status = evidence.get("status")
        if code == 0 and status == "complete":
            return "complete", ""
        detail = evidence.get("error") or evidence.get("errors") or status
        return "partial" if status == "partial" else "failed", str(detail)[:1600]
    return "failed", f"missing evidence; process exit {code}"


def main():
    queue = json.loads(QUEUE.read_text())
    RECEIPTS.mkdir(exist_ok=True)
    receipts = {p.stem: json.loads(p.read_text()) for p in RECEIPTS.glob("*.json")}
    with (STATE / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for job in queue:
            key = job["id"]
            if key in receipts:
                continue
            waiting = False
            while reason := pause_reason():
                summarize(queue, receipts, job, phase="waiting_for_storage", reason=reason)
                if not waiting:
                    notify(f"Measurement paused: {reason}. See progress.md.")
                    waiting = True
                time.sleep(60)
            if digest(Path(job["preset"])) != job["preset_sha256"]:
                receipts[key] = record(job, "failed", reason="source preset changed")
                continue
            baseline = previous_success(job)
            if baseline:
                out = baseline.parent
                status, reason = "complete", ""
            else:
                plugin_state = STATE / ("unavailable-" + job["family"] + ".json")
                if plugin_state.exists():
                    issue = json.loads(plugin_state.read_text())
                    receipts[key] = record(job, "unavailable", reason=issue["reason"],
                                           first_failure=issue["id"])
                    continue
                out = AUDIO / job["family"] / key / uuid.uuid4().hex[:10]
                out.mkdir(parents=True)
                shutil.copyfile(HOME / "jobs" / (key + ".json"), out / "job.json")
                status, reason = run_job(queue, receipts, job, out)
            plugin_state = STATE / ("unavailable-" + job["family"] + ".json")
            baseline_status = status
            knob_status = "not_run"
            if status == "complete" or (
                status == "partial" and has_usable_ablation(out / "evidence.json")
            ):
                while not (STATE / "knobs-ready").exists():
                    summarize(queue, receipts, job, phase="waiting_for_knob_worker",
                              baseline=str(out / "evidence.json"))
                    time.sleep(5)
                study = out / "knobs"
                existing = study / "evidence.json"
                if existing.exists() and json.loads(existing.read_text()).get("status") == "complete":
                    knob_status = "complete"
                else:
                    study.mkdir(exist_ok=True)
                    knob_status, knob_reason = run_job(
                        queue, receipts, job, study, out / "evidence.json"
                    )
                    if knob_reason and knob_reason != reason:
                        reason = " / ".join(filter(None, (reason, knob_reason)))
                if knob_status != "complete":
                    status = "partial"
            if pause_reason():
                # Preserve the interrupted attempt but keep the job eligible on restart.
                raise OSError("Result volume changed or filled during worker execution")
            render_result(out, job)
            receipts[key] = record(job, status, output=str(out), reason=reason,
                                   baseline_status=baseline_status, knob_status=knob_status)
            p = out / "evidence.json"
            issue_stage = ""
            if p.is_file():
                try:
                    issue_stage = str(json.loads(p.read_text()).get("stage", "")).lower()
                except ValueError:
                    pass
            diagnostic = (reason + " " + (out / "process.log").read_text(errors="replace")[-3500:]).lower()
            denied = any(t in diagnostic for t in ("not activated", "not licensed",
                         "license not found", "no license", "authorization required",
                         "requires activation", "no valid license", "not authorized"))
            if status == "failed" and denied:
                write(plugin_state, {"id": key, "reason": reason or diagnostic[-450:],
                                     "stage": issue_stage, "evidence": str(out)})
                notify(f"{job['family']}: plug-in authorization failed. See progress.md.")
        incomplete = any(r["status"] != "complete" for r in receipts.values())
        summarize(queue, receipts, phase="finished_with_exceptions" if incomplete else "complete")
        if incomplete:
            notify("Measurement finished with exceptions. See progress.md.")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda _signum, _frame: sys.exit(143))
    main()
