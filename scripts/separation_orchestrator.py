from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import imageio_ffmpeg
import numpy as np
import soundfile as sf
from audio_storage import verify_flac

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PLAN = ROOT / "config/separation-local-first.json"
STEM_ALIASES = {"vocal": "vocals", "bowed_strings": "strings", "woodwinds": "wind"}


def now() -> str:
    return datetime.now(UTC).isoformat()


def save(path: Path, value: Any) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def process_environment() -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        TORCH_HOME=str(ROOT / "models/torch"),
        HF_HOME=str(ROOT / "models/huggingface"),
        PYTORCH_ENABLE_MPS_FALLBACK="1",
        OMP_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="4",
    )
    return env


def model_missing(model: dict[str, Any]) -> list[str]:
    paths = [Path(asset["path"]) for asset in model["assets"]]
    for key in ["checkpoint", "config"]:
        if model.get(key):
            paths.append(Path(model[key]))
    return sorted({str(path) for path in paths if not path.is_file()})


def check(plan: dict[str, Any], models: dict[str, dict]) -> dict[str, Any]:
    results = []
    for model in models.values():
        python = ROOT / "environments" / model["environment"] / "bin/python"
        missing = model_missing(model)
        if not python.is_file():
            missing.append(str(python))
        results.append(
            {
                "model": model["id"],
                "status": "assets_ready" if not missing else "missing_assets",
                "missing": missing,
            }
        )
    for song, track in plan["tracks"].items():
        info = sf.info(track["path"])
        if info.samplerate != 44100 or info.channels != 2:
            raise RuntimeError(f"Invalid prepared input: {song}")
    return {
        "checked_at": now(),
        "models": results,
        "ready": sum(row["status"] == "assets_ready" for row in results),
        "total": len(results),
    }


def ensure_api(plan: dict[str, Any]) -> None:
    work = Path(plan["api_work_dir"])
    state_path = work / "state.json"
    python = str(ROOT / ".venv/bin/python")
    script = str(ROOT / "scripts/mvsep_batch.py")
    if not state_path.exists():
        subprocess.run(
            [
                python,
                script,
                "prepare",
                "--work-dir",
                str(work),
                "--plan",
                plan["api_plan"],
            ],
            check=True,
        )
    state = json.loads(state_path.read_text())
    if state["status"] == "complete":
        return
    if state["status"] == "stopped":
        print(
            json.dumps({"event": "api_needs_review", "error": state.get("error")}),
            flush=True,
        )
        return
    if not alive(state.get("worker_pid")):
        subprocess.run(
            [
                python,
                script,
                "launch",
                "--work-dir",
                str(work),
                "--key-file",
                plan["key_file"],
            ],
            check=True,
        )
    for _ in range(60):
        state = json.loads(state_path.read_text())
        if any(job.get("hash") for job in state["jobs"]):
            return
        if state["status"] == "stopped":
            print(
                json.dumps({"event": "api_needs_review", "error": state.get("error")}),
                flush=True,
            )
            return
        time.sleep(2)
    raise RuntimeError(
        "API submission is not confirmed; inspect the saved API state before resuming"
    )


def link_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        os.link(source, destination)


def make_mp3(source: Path) -> Path:
    target = source.with_suffix(".mp3")
    if not target.exists():
        temporary = target.with_name(target.stem + ".partial.mp3")
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run(
            [
                ffmpeg,
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-i",
                str(source),
                "-c:a",
                "libmp3lame",
                "-b:a",
                "320k",
                str(temporary),
            ],
            check=True,
        )
        subprocess.run(
            [
                ffmpeg,
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(temporary),
                "-f",
                "null",
                "-",
            ],
            check=True,
        )
        temporary.replace(target)
    return target


def collect_api(plan: dict[str, Any]) -> None:
    base = Path(plan["work_dir"])
    for directory in [plan["api_work_dir"]]:
        state_path = Path(directory) / "state.json"
        if not state_path.exists():
            continue
        state = json.loads(state_path.read_text())
        for job in state["jobs"]:
            if job["status"] != "downloaded":
                continue
            model_id = "mvsep-" + "-".join(
                str(value) for value in job["settings"].values()
            )
            for item in job["outputs"]:
                path = Path(item["path"])
                stem = item["stem"]
                if plan.get("execution_order") == "local_first" and stem != job["stem"]:
                    continue
                if stem == "other":
                    stem = "no-" + job["stem"]
                part = job["stem"] if stem.startswith(job["stem"]) else stem
                dest = (
                    base / "by-part" / job["song"] / part / f"{model_id}__{stem}.flac"
                )
                link_file(path, dest)
                link_file(make_mp3(path), dest.with_suffix(".mp3"))


def export_local(
    plan: dict[str, Any], job: dict[str, Any], model: dict[str, Any]
) -> list[dict]:
    output = Path(job["output"])
    source_info = sf.info(job["input"])
    files = sorted(output.glob("*.wav"))
    if not files:
        raise RuntimeError("Model produced no audio files")
    selected = job.get("selected_outputs")
    if selected is not None:
        missing = set(selected) - {path.stem for path in files}
        if missing:
            raise RuntimeError(
                "Requested outputs are missing: " + ", ".join(sorted(missing))
            )
    records = []
    verified_flacs = []
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    for raw in files:
        stem = raw.stem
        if selected is not None and stem not in selected:
            continue
        if stem in model.get("excluded_output_stems", []):
            continue
        info = sf.info(raw)
        if selected is not None and (
            info.channels != source_info.channels
            or info.samplerate != source_info.samplerate
        ):
            raise RuntimeError(f"Output dimensions mismatch: {raw.name}")
        if abs(info.duration - source_info.duration) > max(0.05, 2 / info.samplerate):
            raise RuntimeError(f"Output duration mismatch: {raw.name}")
        peak = 0.0
        for block in sf.blocks(raw, blocksize=441000, dtype="float32", always_2d=True):
            if not np.isfinite(block).all():
                raise RuntimeError(f"Non-finite output: {raw.name}")
            peak = max(peak, float(np.max(np.abs(block))))
        if selected is not None and peak == 0:
            raw.unlink()
            raise RuntimeError(f"Output is silent: {raw.name}")
        gain = min(1.0, 0.98 / peak) if peak else 1.0
        flac, mp3 = raw.with_suffix(".flac"), raw.with_suffix(".mp3")
        for target, codec in [
            (flac, ["-c:a", "flac", "-sample_fmt", "s32"]),
            (mp3, ["-c:a", "libmp3lame", "-b:a", "320k"]),
        ]:
            temporary = target.with_name(target.stem + ".partial" + target.suffix)
            subprocess.run(
                [
                    ffmpeg,
                    "-nostdin",
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    str(raw),
                    "-af",
                    f"volume={gain:.12g}",
                    *codec,
                    str(temporary),
                ],
                check=True,
            )
            subprocess.run(
                [
                    ffmpeg,
                    "-nostdin",
                    "-v",
                    "error",
                    "-i",
                    str(temporary),
                    "-f",
                    "null",
                    "-",
                ],
                check=True,
            )
            temporary.replace(target)
        verification = verify_flac(raw, flac, gain)
        verified_flacs.append(verification)
        save(output / "flac-validation.json", {"outputs": verified_flacs})
        raw.unlink()
        part = STEM_ALIASES.get(stem, stem)
        destination = Path(plan["work_dir"]) / "by-part" / job["song"] / part
        for path in [flac, mp3]:
            link_file(path, destination / (model["id"] + path.suffix))
        records.append(
            {
                "stem": part,
                "raw": str(raw),
                "raw_retained": False,
                "flac_validation": verification,
                "flac": str(flac),
                "mp3": str(mp3),
                "sample_rate": info.samplerate,
                "channels": info.channels,
                "frames": info.frames,
                "peak": peak,
                "listening_gain": gain,
                "listening_review": "not_reviewed",
            }
        )
    if selected is not None:
        for raw in files:
            if raw.stem not in selected:
                raw.unlink()
    return records


def local_first_jobs(plan: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    reused = []
    for song, track in plan["tracks"].items():
        if (
            hashlib.sha256(Path(track["path"]).read_bytes()).hexdigest()
            != track["sha256"]
        ):
            raise RuntimeError(f"Prepared input has changed: {song}")
        instrument_map = json.loads(Path(track["instrument_map"]).read_text())
        if instrument_map["revision"] != track["instrument_map_revision"]:
            raise RuntimeError(f"Instrument map has changed: {song}")
        layers = {layer["layer_id"] for layer in instrument_map["layers"]}
        confirmed = {
            layer["layer_id"]
            for layer in instrument_map["layers"]
            if layer["presence"] == "confirmed"
        }
        if instrument_map["source_id"] != track["source_id"]:
            raise RuntimeError(f"Instrument map has a different source: {song}")
        for target in track["targets"]:
            if (
                not target["target_layer_ids"]
                or not set(target["target_layer_ids"]) <= layers
            ):
                raise RuntimeError(
                    f"Unknown instrument-map target: {song}/{target['stem']}"
                )
            if not set(target["target_layer_ids"]) <= confirmed:
                raise RuntimeError(
                    f"Instrument presence is unconfirmed: {song}/{target['stem']}"
                )
    for item in plan.get("reused_outputs", []):
        track = plan["tracks"][item["song"]]
        if item["stem"] not in {target["stem"] for target in track["targets"]}:
            raise RuntimeError("Reused output contains an unrequested instrument")
        if item["input_sha256"] != track["sha256"]:
            raise RuntimeError("Reused output has a different prepared input")
        valid = all(
            Path(item[key]).is_file()
            and hashlib.sha256(Path(item[key]).read_bytes()).hexdigest()
            == item[key + "_sha256"]
            for key in ["flac", "mp3"]
        )
        if valid:
            reused.append(item)
        else:
            print(
                json.dumps(
                    {
                        "event": "reuse_unavailable",
                        "song": item["song"],
                        "stem": item["stem"],
                    }
                ),
                flush=True,
            )
    available = {(item["song"], item["stem"]) for item in reused}
    jobs = []
    for original in plan["local_jobs"]:
        job = dict(original)
        track = plan["tracks"][job["song"]]
        if job["input"] != track["path"] or job["input_sha256"] != track["sha256"]:
            raise RuntimeError("Local job has a different prepared input")
        requested = {target["stem"] for target in track["targets"]}
        if any(
            STEM_ALIASES.get(stem, stem) not in requested for stem in job["targets"]
        ):
            raise RuntimeError("Local job contains an unrequested target")
        job["targets"] = [
            stem
            for stem in job["targets"]
            if (job["song"], STEM_ALIASES.get(stem, stem)) not in available
        ]
        job["selected_outputs"] = job["targets"]
        if job["targets"]:
            jobs.append(job)
    return jobs, reused


def prepare_api_fallback(plan: dict[str, Any], state: dict[str, Any]) -> bool:
    available = {(item["song"], item["stem"]) for item in state["reused_outputs"]}
    for job in plan["local_jobs"]:
        record = state["jobs"].get(job["id"], {})
        if record.get("status") == "complete":
            available.update(
                (job["song"], item["stem"]) for item in record.get("outputs", [])
            )
    template = json.loads(Path(plan["api_fallback_plan"]).read_text())
    requested = {
        (song, target["stem"])
        for song, track in plan["tracks"].items()
        for target in track["targets"]
    }
    if {(job["song"], job["stem"]) for job in template["jobs"]} != requested:
        raise RuntimeError(
            "API fallback targets do not match the instrument map selection"
        )
    jobs = [
        job for job in template["jobs"] if (job["song"], job["stem"]) not in available
    ]
    state["api_fallback_targets"] = [
        {"song": job["song"], "stem": job["stem"]} for job in jobs
    ]
    if not jobs:
        return False
    fallback = {**template, "jobs": jobs, "download_residuals": False}
    api_state_path = Path(plan["api_work_dir"]) / "state.json"
    if api_state_path.exists():
        previous = json.loads(api_state_path.read_text())
        expected = [(job["song"], job["stem"], job["settings"]) for job in jobs]
        actual = [
            (job["song"], job["stem"], job["settings"]) for job in previous["jobs"]
        ]
        if actual != expected:
            raise RuntimeError(
                "Saved API targets differ; inspect the existing batch before resuming"
            )
    save(Path(plan["api_plan"]), fallback)
    return True


def run(plan: dict[str, Any], models: dict[str, dict], validate: bool = False) -> None:
    base = Path(plan["work_dir"])
    base.mkdir(parents=True, exist_ok=True)
    name = "model-validation" if validate else "workflow"
    state_path = base / f"{name}.json"
    local_first = plan.get("execution_order") == "local_first" and not validate
    with (base / f"{name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = plan["local_jobs"]
        reused: list[dict] = []
        if local_first:
            jobs, reused = local_first_jobs(plan)
        if validate:
            jobs = list(
                {
                    job["model_id"]: {
                        **job,
                        "output": str(base / "validation" / job["model_id"]),
                    }
                    for job in jobs
                }.values()
            )
        state: dict[str, Any] = (
            json.loads(state_path.read_text())
            if state_path.exists()
            else {"created_at": now(), "jobs": {}}
        )
        state.update(status="running", worker_pid=os.getpid())
        if local_first:
            fingerprint = hashlib.sha256(
                json.dumps(plan, sort_keys=True).encode()
            ).hexdigest()
            if state.get("plan_sha256", fingerprint) != fingerprint:
                raise RuntimeError(
                    "Execution plan has changed; use a separate work directory"
                )
            state.update(
                plan_sha256=fingerprint,
                execution_order="local_first",
                reused_outputs=reused,
                listening_review="not_reviewed",
            )
        save(state_path, state)
        for job in jobs:
            identifier = job["model_id"] if validate else job["id"]
            previous = state["jobs"].get(identifier, {})
            if previous.get("status") in {"complete", "failed"}:
                if local_first and previous["status"] == "complete":
                    previous["outputs"] = [
                        item
                        for item in previous.get("outputs", [])
                        if Path(item["flac"]).is_file()
                        and Path(item["mp3"]).is_file()
                        and hashlib.sha256(Path(item["flac"]).read_bytes()).hexdigest()
                        == item["flac_validation"]["flac_sha256"]
                    ]
                continue
            model = models[job["model_id"]]
            missing = model_missing(model)
            record = {"status": "running", "started_at": now(), "model": model["id"]}
            state["jobs"][identifier] = record
            output = Path(job["output"])
            output.mkdir(parents=True, exist_ok=True)
            job_path = output / "job.json"
            save(job_path, {**job, "model": model})
            save(state_path, state)
            try:
                if missing:
                    raise RuntimeError("Missing assets: " + ", ".join(missing))
                if local_first and not set(job["targets"]) <= set(model["targets"]):
                    raise RuntimeError(
                        "Local model does not support the requested targets"
                    )
                python = ROOT / "environments" / model["environment"] / "bin/python"
                command = [
                    str(python),
                    "-u",
                    str(ROOT / "scripts/separation_model_worker.py"),
                    "--job",
                    str(job_path),
                ] + (["--validate"] if validate else [])
                with (output / "worker.log").open("ab", buffering=0) as log:
                    result = subprocess.run(
                        command,
                        cwd=ROOT,
                        env=process_environment(),
                        stdout=log,
                        stderr=log,
                        check=False,
                    )
                if result.returncode:
                    raise RuntimeError(
                        f"Model worker failed with exit code {result.returncode}"
                    )
                if not validate:
                    record["outputs"] = export_local(plan, job, model)
                record.update(status="complete", completed_at=now())
            except (
                OSError,
                ValueError,
                RuntimeError,
                subprocess.SubprocessError,
            ) as error:
                record.update(status="failed", error=str(error), completed_at=now())
            save(state_path, state)
            print(json.dumps({"job": identifier, **record}), flush=True)
        api_needed = not validate
        if local_first:
            api_needed = prepare_api_fallback(plan, state)
            save(state_path, state)
            if api_needed:
                ensure_api(plan)
            else:
                state["api_status"] = "not_needed"
        if api_needed:
            api_state = Path(plan["api_work_dir"]) / "state.json"
            while True:
                api = json.loads(api_state.read_text())
                collect_api(plan)
                if api["status"] in {"complete", "stopped"}:
                    break
                if not alive(api.get("worker_pid")):
                    raise RuntimeError("API worker exited before completing the batch")
                time.sleep(60)
            for directory in [plan["api_work_dir"]]:
                subprocess.run(
                    [
                        str(ROOT / ".venv/bin/python"),
                        str(ROOT / "scripts/mvsep_batch.py"),
                        "mp3",
                        "--work-dir",
                        directory,
                    ],
                    check=True,
                )
            collect_api(plan)
            state["api_status"] = api["status"]
        state["status"] = (
            "partial"
            if any(job["status"] == "failed" for job in state["jobs"].values())
            else "complete"
        )
        if state.get("api_status") == "stopped":
            state["status"] = "partial"
        if local_first:
            state["technical_status"] = (
                "complete" if state["api_status"] != "stopped" else "partial"
            )
            state["status"] = "partial"
        state["completed_at"] = now()
        state["worker_pid"] = None
        save(state_path, state)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=["check", "validate", "run", "launch", "status"]
    )
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    if plan.get("execution_order") != "local_first":
        raise SystemExit("Only instrument-map local-first plans are supported")
    if args.action in {"run", "launch", "validate"} and not (
        plan["local_jobs"]
        or any(track.get("targets") for track in plan["tracks"].values())
    ):
        raise SystemExit(
            "No extraction jobs are configured. Analyze the song instrument map first."
        )
    models = {
        model["id"]: model
        for model in json.loads(Path(plan["registry"]).read_text())["models"]
    }
    base = Path(plan["work_dir"])
    base.mkdir(parents=True, exist_ok=True)
    if args.action == "check":
        result = check(plan, models)
        save(base / "preflight.json", result)
        print(json.dumps(result), flush=True)
    elif args.action in {"run", "validate"}:
        run(plan, models, validate=args.action == "validate")
    elif args.action == "launch":
        state_path = base / "workflow.json"
        if state_path.exists():
            existing = json.loads(state_path.read_text())
            if existing.get("status") == "running" and alive(
                existing.get("worker_pid")
            ):
                print(
                    json.dumps({"already_running": True, "pid": existing["worker_pid"]})
                )
                return
        with (base / "orchestrator.log").open("ab", buffering=0) as log:
            worker = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    str(Path(__file__).resolve()),
                    "run",
                    "--plan",
                    str(args.plan.resolve()),
                ],
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=True,
            )
        if shutil.which("caffeinate"):
            subprocess.Popen(
                ["caffeinate", "-i", "-w", str(worker.pid)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        print(json.dumps({"pid": worker.pid, "log": str(base / "orchestrator.log")}))
    else:
        path = base / "workflow.json"
        state: dict[str, Any] = (
            json.loads(path.read_text()) if path.exists() else {"status": "prepared"}
        )
        counts: dict[str, int] = {}
        for job in state.get("jobs", {}).values():
            counts[job["status"]] = counts.get(job["status"], 0) + 1
        print(
            json.dumps(
                {
                    "status": state["status"],
                    "local_jobs": counts,
                    "api": state.get("api_status")
                    or (
                        json.loads(
                            (Path(plan["api_work_dir"]) / "state.json").read_text()
                        )["status"]
                        if (Path(plan["api_work_dir"]) / "state.json").exists()
                        else "not_started"
                    ),
                    "reused_outputs": len(state.get("reused_outputs", [])),
                    "technical_status": state.get("technical_status"),
                }
            )
        )


if __name__ == "__main__":
    main()
