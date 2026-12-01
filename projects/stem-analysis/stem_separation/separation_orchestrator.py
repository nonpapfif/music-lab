from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

import imageio_ffmpeg
import numpy as np
import soundfile as sf

from . import runtime
from .audio_storage import verify_flac
from .mvsep_batch import can_run as can_run_api
from .mvsep_batch import validate_output as validate_api_output
from .mvsep_batch import verify_saved_request
from .registry import read_models
from .runtime import (
    ROOT,
    assets_root,
    engine_environment,
    keep_awake_until_exit,
    model_worker_command,
    now,
)
from .separation_model_worker import file_sha256, model_sha256

DEFAULT_PLAN = ROOT / "config/separation-local-first.json"
STEM_ALIASES = {"vocal": "vocals", "bowed_strings": "strings", "woodwinds": "wind"}
shutil = runtime.shutil


def load_plan(path: Path) -> dict[str, Any]:
    plan: dict[str, Any] = json.loads(path.read_text())
    if path.resolve() != DEFAULT_PLAN:
        return plan

    for key in ("registry", "work_dir", "api_work_dir", "api_plan", "api_fallback_plan"):
        plan[key] = str(ROOT / plan[key])
    for track in plan["tracks"].values():
        for key in ("path", "instrument_map"):
            track[key] = str(ROOT / track[key])
    for job in plan["local_jobs"]:
        for key in ("input", "output"):
            job[key] = str(ROOT / job[key])
    for output in plan["reused_outputs"]:
        for key in ("flac", "mp3", "provenance"):
            output[key] = str(ROOT / output[key])
    return plan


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


def process_environment(*, engine_path: bool = False) -> dict[str, str]:
    env = engine_environment() if engine_path else os.environ.copy()
    env.update(
        TORCH_HOME=str(assets_root() / "models/torch"),
        HF_HOME=str(assets_root() / "models/huggingface"),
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
        python = assets_root() / "environments" / model["environment"] / "bin/python"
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


def ensure_api(plan: dict[str, Any], max_paid_jobs: int = 0) -> bool:
    work = Path(plan["api_work_dir"])
    state_path = work / "state.json"
    python = sys.executable
    command = (
        [python, str(ROOT / "scripts/mvsep_batch.py")]
        if __package__ == "musiccopy.separation"
        else [python, "-m", f"{__package__}.mvsep_batch"]
    )
    if not state_path.exists():
        if max_paid_jobs == 0:
            return False
        subprocess.run(
            [
                *command,
                "prepare",
                "--work-dir",
                str(work),
                "--plan",
                plan["api_plan"],
            ],
            check=True,
        )
    state = json.loads(state_path.read_text())
    if state["status"] in {"complete", "stopped"}:
        return True
    if not alive(state.get("worker_pid")):
        if not can_run_api(state, max_paid_jobs):
            return True
        previous_update = state.get("updated_at")
        subprocess.run(
            [
                *command,
                "launch",
                "--work-dir",
                str(work),
                "--max-paid-jobs",
                str(max_paid_jobs),
            ]
            + (["--key-file", plan["key_file"]] if plan.get("key_file") else []),
            check=True,
        )
        for _ in range(60):
            state = json.loads(state_path.read_text())
            if state.get("updated_at") != previous_update:
                return True
            time.sleep(2)
        raise RuntimeError(
            "API worker start is not confirmed; inspect the saved API state before resuming"
        )
    return True


def link_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not destination.is_symlink() and source.samefile(destination):
        return
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}")
    try:
        os.link(source, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def link_outputs(flac: Path, mp3: Path, destination: Path, model_id: str) -> None:
    link_file(flac, destination / (model_id + ".flac"))
    link_file(mp3, destination / (model_id + ".mp3"))


def _channel_energy(samples: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->j", samples, samples)


def _matches_mp3_block(source: np.ndarray, decoded: np.ndarray, interior: slice) -> bool:
    # LAME removes part of the highest band. Reduce its weight in the comparison.
    power = _channel_energy(source)
    if len(source) >= 3:
        source = np.pad(source, ((1, 1), (0, 0)))
        decoded = np.pad(decoded, ((1, 1), (0, 0)))
        source = (source[:-2] + 2 * source[1:-1] + source[2:]) * 0.25
        decoded = (decoded[:-2] + 2 * decoded[1:-1] + decoded[2:]) * 0.25
    # Keep source context in the loss budget so that ringing around transients
    # at a block boundary is judged against the transient itself.
    smoothed_power = _channel_energy(source)
    source = source[interior]
    decoded = decoded[interior]
    error = decoded - source
    error_power = _channel_energy(error)
    # Allow lossy residual and quiet stereo leakage, while keeping the floor relative
    # to the signal so near-silent stems still have to match.
    loss = 0.25 * smoothed_power + 0.002 * power + 0.0001 * power.max()
    if not np.all(error_power <= loss + 1e-18):
        return False

    if len(source) >= 64:
        # Compare zero lag to each adjacent lag on the same sample pairs. A real
        # shift improves the match by roughly the energy of the first difference.
        step = source[1:] - source[:-1]
        margin = 0.75 * _channel_energy(step) + 0.15 * error_power + 1e-6 * power
        early = 2 * np.einsum("ij,ij->j", error[:-1], step)
        late = -2 * np.einsum("ij,ij->j", error[1:], step)
        if np.any((smoothed_power > 0.01 * power) & (np.maximum(early, late) > margin)):
            return False

    if source.shape[1] == 2:
        side = source[:, 0] - source[:, 1]
        swapped_error = decoded[:, 0] - decoded[:, 1] + side
        if np.dot(swapped_error, swapped_error) < 0.25 * np.dot(side, side):
            return False
    return True


def _matches_mp3_edge(
    source: np.ndarray, decoded: np.ndarray, padding: np.ndarray | None = None
) -> bool:
    peak = np.max(np.abs(source), axis=0)
    noise = np.median(np.abs(decoded - source), axis=0)
    leakage = 0.01 * peak.max() + 1e-9
    # Allow ringing around the zero-padded edge, relative to the nearby source.
    if padding is not None and np.any(
        np.max(np.abs(padding), axis=0, initial=0) > 0.25 * peak + 2 * noise + leakage
    ):
        return False

    # A cut or a misplaced onset can have the same decoded length. At the edge,
    # compare the match to the source against successively longer zeroed intervals.
    edge = source[:46]
    evidence = np.cumsum(edge * (edge - 2 * decoded[:46]), axis=0)
    limit = (0.25 * peak + leakage) ** 2 + 3 * np.arange(1, len(edge) + 1)[:, None] * noise**2
    return bool(np.all(evidence <= limit))


def valid_mp3(path: Path, source_info: Any, expected_sha256: str | None = None) -> bool:
    try:
        if path.is_symlink() or (expected_sha256 and file_sha256(path) != expected_sha256):
            return False
        with sf.SoundFile(path) as audio, sf.SoundFile(source_info.name) as source:
            if (
                audio.format != "MP3"
                or audio.channels != source.channels
                or audio.samplerate != source.samplerate
                or source.frames != source_info.frames
                or source.channels != source_info.channels
                or source.samplerate != source_info.samplerate
            ):
                return False
            # End discard is capped at one MPEG frame. After the 1105-sample
            # initial skip, the first 1152 encoded samples leave 47 decoded
            # samples. Later MPEG frame boundaries have the same remainder.
            frame_size = 1152 if audio.samplerate >= 32000 else 576
            remainder = source.frames % frame_size
            padding = 47 - remainder if 0 < remainder < 47 else 0
            extra = audio.frames - source.frames
            if source.frames <= 0 or extra not in (0, padding):
                return False

            context = 1152
            remaining = source.frames
            previous = np.empty((0, source.channels), dtype=np.float32)
            previous_decoded = previous
            while remaining:
                count = min(65536, remaining)
                original = source.read(count, dtype="float32", always_2d=True)
                decoded = audio.read(count, dtype="float32", always_2d=True)
                if len(original) != count or len(decoded) != count:
                    return False
                remaining -= count
                start = context if len(previous) else 0
                if start == 0 and not _matches_mp3_edge(original[:576], decoded[:576]):
                    return False
                interior = slice(start, -context if remaining else None)
                original = np.concatenate((previous, original))
                decoded = np.concatenate((previous_decoded, decoded))
                if not _matches_mp3_block(original, decoded, interior):
                    return False
                previous = original[-2 * context :]
                previous_decoded = decoded[-2 * context :]
            tail = audio.read(extra, dtype="float32", always_2d=True)
            return len(tail) == extra and _matches_mp3_edge(
                original[-576:][::-1], decoded[-576:][::-1], tail
            )
    except (OSError, ValueError, RuntimeError):
        return False


def make_mp3(
    source: Path,
    target: Path | None = None,
    *,
    expected_sha256: str | None = None,
    force: bool = False,
) -> Path:
    target = target if target is not None else source.with_suffix(".mp3")
    if target.resolve() == source.resolve():
        raise RuntimeError("FLAC and MP3 must use different paths")
    source_info = sf.info(source)
    if (
        not force
        and expected_sha256
        and target.is_file()
        and target.stat().st_mtime_ns >= source.stat().st_mtime_ns
        and valid_mp3(target, source_info, expected_sha256)
    ):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.stem}.{uuid4().hex}.mp3")
    try:
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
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
        if not valid_mp3(temporary, source_info):
            raise RuntimeError(f"MP3 conversion failed verification: {target.name}")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def make_verified_api_mp3(path: Path, state: dict, job: dict, item: dict) -> Path:
    if not item.get("sha256"):
        raise RuntimeError("Saved API output lacks its content identity")
    validate_api_output(path, state["tracks"][job["song"]], item["sha256"])
    return make_mp3(path, expected_sha256=item.get("mp3_sha256"))


class MP3RecoveryError(RuntimeError):
    pass


def restore_output(item: dict, source: Path) -> dict:
    flac, mp3 = Path(item["flac"]), Path(item["mp3"])
    expected = item.get("flac_sha256") or item.get("flac_validation", {}).get("flac_sha256")
    if not expected or flac.is_symlink() or file_sha256(flac) != expected:
        raise RuntimeError(f"FLAC identity check failed: {flac.name}")
    info = sf.info(flac)
    original = sf.info(source)
    if (
        info.format != "FLAC"
        or info.channels != original.channels
        or info.samplerate != original.samplerate
        or info.frames <= 0
        or abs(info.frames - original.frames) > max(441, original.samplerate * 0.05)
    ):
        raise RuntimeError(f"Invalid FLAC dimensions: {flac.name}")
    try:
        make_mp3(flac, mp3, expected_sha256=item.get("mp3_sha256"))
        digest = file_sha256(mp3)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        raise MP3RecoveryError(f"Could not restore MP3 from valid FLAC: {flac.name}") from error
    return {**item, "flac_sha256": expected, "mp3_sha256": digest}


def collect_api(plan: dict[str, Any], state: dict) -> set[tuple[str, str]]:
    base = Path(plan["work_dir"])
    available = set()
    for job in state["jobs"]:
        if job["status"] != "downloaded":
            continue
        model_id = "mvsep-" + "-".join(str(value) for value in job["settings"].values())
        for item in job["outputs"]:
            path = Path(item["path"])
            stem = item["stem"]
            if plan.get("execution_order") == "local_first" and stem != job["stem"]:
                continue
            try:
                mp3 = make_verified_api_mp3(path, state, job, item)
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                print(json.dumps({"event": "api_output_unavailable", "error": str(error)}))
                continue
            if stem == "other":
                stem = "no-" + job["stem"]
            part = job["stem"] if stem.startswith(job["stem"]) else stem
            dest = base / "by-part" / job["song"] / part / f"{model_id}__{stem}.flac"
            link_file(path, dest)
            link_file(mp3, dest.with_suffix(".mp3"))
            available.add((job["song"], item["stem"]))
    return available


def export_stem(job: dict[str, Any], raw: Path, source_info: Any) -> dict:
    stem = raw.stem
    selected = job.get("selected_outputs")
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    info = sf.info(raw)
    if selected is not None and (
        info.channels != source_info.channels or info.samplerate != source_info.samplerate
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
    temporary = flac.with_name(f".{flac.stem}.{uuid4().hex}.flac")
    try:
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
                "-c:a",
                "flac",
                "-sample_fmt",
                "s32",
                str(temporary),
            ],
            check=True,
        )
        verification = verify_flac(raw, temporary, gain)
        temporary.replace(flac)
    finally:
        temporary.unlink(missing_ok=True)
    verification["flac"] = str(flac)
    return {
        "stem": STEM_ALIASES.get(stem, stem),
        "raw": str(raw),
        "raw_retained": True,
        "flac_validation": verification,
        "flac_sha256": verification["flac_sha256"],
        "mp3_sha256": None,
        "flac": str(flac),
        "mp3": str(mp3),
        "sample_rate": info.samplerate,
        "channels": info.channels,
        "frames": info.frames,
        "peak": peak,
        "listening_gain": gain,
        "listening_review": "not_reviewed",
    }


def export_local(
    plan: dict[str, Any],
    job: dict[str, Any],
    model: dict[str, Any],
    persist: Callable[[list[dict]], None] | None = None,
) -> list[dict]:
    output = Path(job["output"])
    source_info = sf.info(job["input"])
    files = sorted(output.glob("*.wav"))
    selected = job.get("selected_outputs")
    expected = set(selected or ()) - set(model.get("excluded_output_stems", []))
    missing = expected - {path.stem for path in files}
    errors = [f"Requested outputs are missing: {', '.join(sorted(missing))}"] if missing else []
    if not files and not errors:
        raise RuntimeError("Model produced no audio files")
    records: list[dict] = []
    delivery_errors = []
    for raw in files:
        if selected is not None and raw.stem not in expected:
            if raw.stem not in selected:
                raw.unlink()
            continue
        if raw.stem in model.get("excluded_output_stems", []):
            continue
        try:
            record = export_stem(job, raw, source_info)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            errors.append(str(error))
            continue
        records.append(record)
        save(
            output / "flac-validation.json",
            {
                "outputs": [item["flac_validation"] for item in records],
            },
        )
        if persist:
            persist(records)
        try:
            flac = Path(record["flac"])
            mp3 = make_mp3(flac, force=True)
            destination = Path(plan["work_dir"]) / "by-part" / job["song"] / record["stem"]
            link_outputs(flac, mp3, destination, model["id"])
            record["mp3_sha256"] = file_sha256(mp3)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            delivery_errors.append(f"{record['stem']}: {error}")
            continue
        raw.unlink()
        record["raw_retained"] = False
        if persist:
            persist(records)
    if delivery_errors:
        raise MP3RecoveryError("; ".join(delivery_errors + errors))
    if errors:
        raise RuntimeError("; ".join(errors))
    return records


def local_first_jobs(
    plan: dict[str, Any],
    previous_reuse: list[dict] | None = None,
) -> tuple[list[dict], list[dict]]:
    reused = []
    for song, track in plan["tracks"].items():
        if file_sha256(Path(track["path"])) != track["sha256"]:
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
            if not target["target_layer_ids"] or not set(target["target_layer_ids"]) <= layers:
                raise RuntimeError(f"Unknown instrument-map target: {song}/{target['stem']}")
            if not set(target["target_layer_ids"]) <= confirmed:
                raise RuntimeError(f"Instrument presence is unconfirmed: {song}/{target['stem']}")
    reuse_items = plan.get("reused_outputs", [])
    settings_by_target = {}
    if reuse_items and plan.get("api_fallback_plan"):
        template = json.loads(Path(plan["api_fallback_plan"]).read_text())
        settings_by_target = {
            (job["song"], job["stem"]): job["settings"] for job in template["jobs"]
        }
    previous_by_target = {(item["song"], item["stem"]): item for item in (previous_reuse or [])}
    for item in reuse_items:
        track = plan["tracks"][item["song"]]
        if item["stem"] not in {target["stem"] for target in track["targets"]}:
            raise RuntimeError("Reused output contains an unrequested instrument")
        if item.get("input_sha256") != track["sha256"]:
            raise RuntimeError("Reused output has a different prepared input")
        try:
            settings = settings_by_target.get((item["song"], item["stem"]))
            if not settings or item.get("model_settings") != settings:
                raise RuntimeError("Reused output lacks matching API model settings")
            previous = previous_by_target.get((item["song"], item["stem"]), {})
            stable_keys = ("flac", "mp3", "flac_sha256", "input_sha256", "model_settings")
            if previous.get("mp3_sha256") and all(
                previous.get(key) == item.get(key) for key in stable_keys
            ):
                item = {**item, "mp3_sha256": previous["mp3_sha256"]}
            reused.append(restore_output(item, Path(track["path"])))
        except MP3RecoveryError:
            raise
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            print(
                json.dumps(
                    {
                        "event": "reuse_unavailable",
                        "song": item["song"],
                        "stem": item["stem"],
                        "error": str(error),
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
        if any(STEM_ALIASES.get(stem, stem) not in requested for stem in job["targets"]):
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
        available.update((job["song"], item["stem"]) for item in record.get("outputs", []))
    requested = {
        (song, target["stem"])
        for song, track in plan["tracks"].items()
        for target in track["targets"]
    }
    missing = requested - available
    state["api_fallback_targets"] = [{"song": song, "stem": stem} for song, stem in sorted(missing)]
    state.pop("api_saved_extra_pending", None)
    if not missing:
        return False
    template_path = Path(plan["api_fallback_plan"])
    template = json.loads(template_path.read_text())
    if {(job["song"], job["stem"]) for job in template["jobs"]} != requested:
        raise RuntimeError("API fallback targets do not match the instrument map selection")
    jobs = [job for job in template["jobs"] if (job["song"], job["stem"]) in missing]
    tracks = {}
    for song in {job["song"] for job in jobs}:
        track = plan["tracks"][song]
        supplied = template["tracks"][song]
        # The template supplies model settings. Upload only the verified plan input.
        path = Path(track["path"]).resolve(strict=True)
        if file_sha256(path) != track["sha256"] or (
            supplied.get("source_id") and supplied["source_id"] != track.get("source_id")
        ):
            raise RuntimeError(f"API fallback has a different prepared input: {song}")
        tracks[song] = {**track, "path": str(path)}
    fallback = {**template, "tracks": tracks, "jobs": jobs, "download_residuals": False}
    api_state_path = Path(plan["api_work_dir"]) / "state.json"
    if api_state_path.exists():
        previous = json.loads(api_state_path.read_text())
        expected = {
            (job["song"], job["stem"]): (job["settings"], job.get("selected_outputs"))
            for job in template["jobs"]
        }
        saved = set()
        for job in previous["jobs"]:
            key = job["song"], job["stem"]
            old_track = previous.get("tracks", {}).get(job["song"], {})
            current = plan["tracks"].get(job["song"], {})
            if (
                key in saved
                or expected.get(key) != (job["settings"], job.get("selected_outputs"))
                or not old_track.get("sha256")
                or old_track["sha256"] != current.get("sha256")
            ):
                raise RuntimeError("Saved API job identity differs; inspect the existing batch")
            if job.get("hash") and job["status"] != "downloaded":
                verify_saved_request(job, previous)
            saved.add(key)
        if not missing <= saved or previous.get("download_residuals", True):
            raise RuntimeError("Saved API scope differs; inspect the existing batch")
        # Saved jobs can include a target since recovered locally. Never submit it again.
        state["api_saved_extra_pending"] = any(
            (job["song"], job["stem"]) not in missing and not job.get("hash")
            for job in previous["jobs"]
        )
        return True
    save(Path(plan["api_plan"]), fallback)
    return True


def run(
    plan: dict[str, Any],
    models: dict[str, dict],
    validate: bool = False,
    max_paid_jobs: int = 0,
) -> None:
    base = Path(plan["work_dir"])
    base.mkdir(parents=True, exist_ok=True)
    name = "model-validation" if validate else "workflow"
    state_path = base / f"{name}.json"
    local_first = plan.get("execution_order") == "local_first" and not validate
    with (base / f"{name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = plan["local_jobs"]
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

        def block_reuse(message: str) -> None:
            state.update(
                status="partial",
                technical_status="partial",
                error=message,
                worker_pid=None,
            )
            save(state_path, state)

        state.update(status="running", worker_pid=os.getpid())
        if local_first:
            fingerprint = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
            if state.get("plan_sha256", fingerprint) != fingerprint:
                raise RuntimeError("Execution plan has changed; use a separate work directory")
            try:
                jobs, reused = local_first_jobs(plan, state.get("reused_outputs"))
            except MP3RecoveryError as error:
                block_reuse(str(error))
                return
            state.update(
                plan_sha256=fingerprint,
                execution_order="local_first",
                reused_outputs=reused,
                listening_review="not_reviewed",
            )
        state.pop("error", None)
        save(state_path, state)
        delivery_blocked = []
        for job in jobs:
            identifier = job["model_id"] if validate else job["id"]
            previous = state["jobs"].get(identifier, {})
            model = models.get(job["model_id"])
            if model is None:
                block_reuse(f"Local model identity is unavailable: {job['model_id']}")
                return
            missing = model_missing(model)
            source = Path(job["input"])
            input_digest = file_sha256(source)
            if job.get("input_sha256", input_digest) != input_digest:
                raise RuntimeError("Prepared input has changed")
            identity = {
                "input_sha256": input_digest,
                "model_sha256": model_sha256(model) if not missing else None,
            }
            previous_outputs = previous.get("outputs", [])
            changed = any(previous.get(key) != value for key, value in identity.items())
            assets_recovered = (
                previous.get("status") == "failed"
                and not previous_outputs
                and previous.get("input_sha256") == input_digest
                and previous.get("model_sha256") is None
                and not missing
                and previous.get("error", "").startswith("Missing assets:")
            )
            if previous and changed and not assets_recovered:
                block_reuse("Saved local output identity differs; use a separate work directory")
                return
            if previous_outputs:
                restored = []
                for item in previous["outputs"]:
                    try:
                        item = restore_output(item, source)
                    except MP3RecoveryError as error:
                        block_reuse(str(error))
                        return
                    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
                        continue
                    destination = base / "by-part" / job["song"] / item["stem"]
                    link_outputs(Path(item["flac"]), Path(item["mp3"]), destination, model["id"])
                    restored.append(item)
                if len(restored) != len(previous_outputs) and not local_first:
                    block_reuse("Saved local output failed verification")
                    return
                previous["outputs"] = restored
            if previous.get("status") in {"complete", "failed"} and not assets_recovered:
                # Keep successful stems when another target needs fallback.
                save(state_path, state)
                continue
            if local_first and previous.get("outputs"):
                restored_stems = {item["stem"] for item in previous["outputs"]}
                targets = [
                    stem
                    for stem in job["targets"]
                    if STEM_ALIASES.get(stem, stem) not in restored_stems
                ]
                if not targets:
                    previous.update(status="complete", completed_at=now())
                    save(state_path, state)
                    continue
                job = {**job, "targets": targets, "selected_outputs": targets}
            record = {
                **identity,
                "status": "running",
                "started_at": now(),
                "model": model["id"],
                "outputs": list(previous.get("outputs", [])),
            }
            output = Path(job["output"])
            output.mkdir(parents=True, exist_ok=True)
            job_path = output / "job.json"
            if job_path.exists():
                old_job = json.loads(job_path.read_text())
                if any(old_job.get(key) != value for key, value in identity.items()):
                    if (
                        not assets_recovered
                        or old_job.get("model_sha256") is not None
                        or old_job.get("input_sha256") != input_digest
                    ):
                        block_reuse("Local output directory belongs to another job identity")
                        return
                    save(output / "job-missing-assets.json", old_job)
                    record["previous_error"] = previous["error"]
            elif any(output.glob("*.flac")) or any(output.glob("*.mp3")):
                block_reuse("Existing local audio lacks a saved job identity")
                return
            state["jobs"][identifier] = record
            save(job_path, {**job, **identity, "model": model})
            save(state_path, state)
            try:
                if missing:
                    raise RuntimeError("Missing assets: " + ", ".join(missing))
                if local_first and not set(job["targets"]) <= set(model["targets"]):
                    raise RuntimeError("Local model does not support the requested targets")
                python = assets_root() / "environments" / model["environment"] / "bin/python"
                command = [
                    *model_worker_command(python),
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
                    raise RuntimeError(f"Model worker failed with exit code {result.returncode}")
                if not validate:

                    def persist(outputs: list[dict], record: dict = record) -> None:
                        by_stem = {item["stem"]: item for item in record["outputs"] + outputs}
                        record["outputs"] = list(by_stem.values())
                        save(state_path, state)

                    export_local(plan, job, model, persist)
                record.update(status="complete", completed_at=now())
            except MP3RecoveryError as error:
                record.update(status="failed", error=str(error), completed_at=now())
                delivery_blocked.append(identifier)
            except (
                OSError,
                ValueError,
                RuntimeError,
                subprocess.SubprocessError,
            ) as error:
                record.update(status="failed", error=str(error), completed_at=now())
            save(state_path, state)
            print(json.dumps({"job": identifier, **record}), flush=True)
        if delivery_blocked:
            block_reuse("MP3 delivery needs recovery: " + ", ".join(delivery_blocked))
            return
        if local_first:
            api_available: set[tuple[str, str]] = set()
            try:
                api_needed = prepare_api_fallback(plan, state)
            except (OSError, ValueError, RuntimeError) as error:
                block_reuse(str(error))
                return
            if api_needed:
                save(state_path, state)
                allowance = 0 if state.get("api_saved_extra_pending") else max_paid_jobs
                api_state = Path(plan["api_work_dir"]) / "state.json"
                if (allowance or api_state.exists()) and ensure_api(plan, allowance):
                    while True:
                        api = json.loads(api_state.read_text())
                        if api["status"] in {"complete", "stopped", "budget_blocked", "prepared"}:
                            break
                        if not alive(api.get("worker_pid")):
                            api = json.loads(api_state.read_text())
                            break
                        time.sleep(60)
                    api_available = collect_api(plan, api)
                    state["api_status"] = api["status"]
                else:
                    state["api_status"] = "budget_blocked"
            else:
                state["api_status"] = "not_needed"
            fallback = {(item["song"], item["stem"]) for item in state["api_fallback_targets"]}
            state["technical_status"] = "partial" if fallback - api_available else "complete"
            state["status"] = "partial"
        else:
            state["status"] = (
                "partial"
                if any(job["status"] == "failed" for job in state["jobs"].values())
                else "complete"
            )
        state["completed_at"] = now()
        state["worker_pid"] = None
        save(state_path, state)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["check", "validate", "run", "launch", "status"])
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--mvsep-max-paid-jobs", type=int, default=0)
    args = parser.parse_args()
    if args.mvsep_max_paid_jobs < 0:
        parser.error("--mvsep-max-paid-jobs must be nonnegative")
    plan = load_plan(args.plan)
    if plan.get("execution_order") != "local_first":
        raise SystemExit("Only instrument-map local-first plans are supported")
    if args.action in {"run", "launch", "validate"} and not (
        plan["local_jobs"] or any(track.get("targets") for track in plan["tracks"].values())
    ):
        raise SystemExit(
            "No extraction jobs are configured. Analyze the song instrument map first."
        )
    models = {model["id"]: model for model in read_models(Path(plan["registry"]))}
    base = Path(plan["work_dir"])
    base.mkdir(parents=True, exist_ok=True)
    if args.action == "check":
        result = check(plan, models)
        save(base / "preflight.json", result)
        print(json.dumps(result), flush=True)
    elif args.action in {"run", "validate"}:
        run(
            plan,
            models,
            validate=args.action == "validate",
            max_paid_jobs=args.mvsep_max_paid_jobs,
        )
    elif args.action == "launch":
        state_path = base / "workflow.json"
        if state_path.exists():
            existing = json.loads(state_path.read_text())
            if existing.get("status") == "running" and alive(existing.get("worker_pid")):
                print(json.dumps({"already_running": True, "pid": existing["worker_pid"]}))
                return
        with (base / "orchestrator.log").open("ab", buffering=0) as log:
            worker = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    f"{__package__}.separation_orchestrator",
                    "run",
                    "--plan",
                    str(args.plan.resolve()),
                    "--mvsep-max-paid-jobs",
                    str(args.mvsep_max_paid_jobs),
                ],
                cwd=ROOT,
                env=process_environment(engine_path=True),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=True,
            )
        keep_awake_until_exit(worker.pid)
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
                        json.loads((Path(plan["api_work_dir"]) / "state.json").read_text())[
                            "status"
                        ]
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
