from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from types import FrameType
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from scripts.midi_to_notes import read_midi
from scripts.research_model import (
    KINDS,
    ROOT,
    PitchNetwork,
    chord_shapes,
    decode,
    evaluate_model,
    features,
    harmonic_baseline,
    load_bank,
    make_example,
)

RUN = ROOT / "runs/continuous"
MODELS = ROOT / "models/continuous"
STOP = threading.Event()


def timestamp() -> str:
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat()


def write_json(path: Path, data: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def save_checkpoint(path: Path, data: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(data, temporary)
    temporary.replace(path)


def request_stop(signum: int, frame: FrameType | None) -> None:
    STOP.set()


def checkpoint_data(
    model: PitchNetwork,
    optimizer: torch.optim.Optimizer,
    rng: np.random.Generator,
    trial: int,
    step: int,
    total_steps: int,
    fingerprint: str,
    best_score: float,
    last_validation: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "numpy_rng": json.dumps(rng.bit_generator.state),
        "torch_rng": torch.get_rng_state(),
        "trial": trial,
        "step": step,
        "total_steps": total_steps,
        "fingerprint": fingerprint,
        "best_score": best_score,
        "last_validation": last_validation,
    }


def external_development(model: PitchNetwork) -> dict[str, Any]:
    from scripts.evaluate_notes import score_notes

    root = ROOT / "data/continuous-v1/P3_music"
    audio, rate = sf.read(root / "audio/micamp/micamp_01.wav", dtype="float32", always_2d=True)
    audio = audio[: round(16 * rate)]
    if rate != 48000:
        raise ValueError("Unexpected external development audio format")
    audio = resample_poly(audio, 147, 320, axis=0).astype(np.float32)
    x = features(audio)
    model.eval()
    with torch.no_grad():
        probabilities = model(torch.from_numpy(x[None]).to("mps")).sigmoid().cpu().numpy()[0]
    reference = [
        {**n, "end_seconds": min(n["end_seconds"], 16.0)}
        for n in read_midi(root / "midi/midi_01.mid")
        if n["start_seconds"] < 16
    ]
    estimate = [
        {**n, "end_seconds": min(n["end_seconds"], 16.0)}
        for n in decode(probabilities, 0)
        if n["start_seconds"] < 16
    ]
    result = score_notes(reference, estimate, 0.05, False)
    result["label_status"] = "source_midi_not_human_reviewed"
    result["scope"] = "P3 01 first 16 seconds; external development, not final test"
    model.train()
    return result


def run(worker: Callable[[logging.Logger], None] | None = None) -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("continuous_research")
    logger.setLevel(logging.INFO)
    handler = RotatingFileHandler(RUN / "worker.log", maxBytes=5_000_000, backupCount=3)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    with (RUN / "worker.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM, request_stop)
        signal.signal(signal.SIGINT, request_stop)
        try:
            (worker or work)(logger)
        except Exception:
            logger.exception("Worker failed; launchd may restart from the last checkpoint")
            status_path = RUN / "status.json"
            status = json.loads(status_path.read_text()) if status_path.exists() else {}
            status.update(status="error", updated_at=timestamp(), pid=os.getpid())
            write_json(status_path, status)
            raise


def work(logger: logging.Logger) -> None:
    if (RUN / "STOP").exists():
        write_json(RUN / "status.json", {"status": "stopped", "updated_at": timestamp()})
        return
    config_path = ROOT / "config/continuous-research.json"
    config = json.loads(config_path.read_text())
    bank_root = ROOT / "data/continuous-v1"
    fingerprint = hashlib.sha256(config_path.read_bytes() + (bank_root / "banks.json").read_bytes())
    for name in ("train_p1.npz", "validation_p2.npz"):
        fingerprint.update((bank_root / name).read_bytes())
    for name in ("continuous_research.py", "research_model.py", "prepare_research_data.py"):
        fingerprint.update((ROOT / "scripts" / name).read_bytes())
    identity = fingerprint.hexdigest()
    torch.set_num_threads(config["cpu_threads"])
    if not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS is required for this local worker")
    source_revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    status: dict[str, Any] = {
        "status": "preparing_validation",
        "updated_at": timestamp(),
        "pid": os.getpid(),
        "device": "mps",
        "source_revision": source_revision,
        "data_config_fingerprint": identity,
        "llm_calls": 0,
        "external_api_calls": 0,
        "labels_human_reviewed": False,
        "scope": "Synthetic single notes and strums; clean, drive, delay, octave, drive_delay",
        "continuous_pitch_implemented": False,
        "final_test_run": False,
    }
    write_json(RUN / "status.json", status)
    train_bank = load_bank(bank_root / "train_p1.npz")
    val_bank = load_bank(bank_root / "validation_p2.npz")
    train_shapes, val_shapes = chord_shapes(train_bank), chord_shapes(val_bank)
    val_rng = np.random.default_rng(config["validation_seed"])
    modes = ("clean", "drive", "delay", "octave", "drive_delay")
    validation = [
        make_example(val_bank, val_shapes, val_rng, modes[i % len(modes)])
        for i in range(config["validation_examples"])
    ]
    if not (RUN / "harmonic-baseline.json").exists():
        write_json(RUN / "harmonic-baseline.json", harmonic_baseline(validation))
    latest_path = MODELS / "latest.pt"
    restored = (
        torch.load(latest_path, map_location="cpu", weights_only=True)
        if latest_path.exists()
        else None
    )
    if restored and restored["fingerprint"] != identity:
        raise RuntimeError("Data or configuration changed; preserve checkpoints before a new run")
    progress_path = RUN / "progress.json"
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    if progress and progress["fingerprint"] != identity:
        raise RuntimeError("Progress belongs to a different data or configuration version")
    if restored and restored["trial"] < progress.get("next_trial", 0):
        restored = None
    trial = int(restored["trial"]) if restored else progress.get("next_trial", 0)
    total_steps = int(restored["total_steps"]) if restored else progress.get("total_steps", 0)
    best_score = float(restored["best_score"]) if restored else progress.get("best_score", -1.0)
    logger.info("Starting worker pid=%s trial=%s total_steps=%s", os.getpid(), trial, total_steps)
    while not STOP.is_set() and not (RUN / "STOP").exists():
        settings = config["trials"][trial % len(config["trials"])]
        seed = 104729 + trial
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = PitchNetwork(settings["width"]).to("mps")
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"])
        step = 0
        last_validation = None
        if restored:
            model.load_state_dict(restored["model"])
            optimizer.load_state_dict(restored["optimizer"])
            rng.bit_generator.state = json.loads(restored["numpy_rng"])
            torch.set_rng_state(restored["torch_rng"])
            step = restored["step"]
            last_validation = restored["last_validation"]
            restored = None
        if not latest_path.exists():
            save_checkpoint(
                latest_path,
                checkpoint_data(
                    model,
                    optimizer,
                    rng,
                    trial,
                    step,
                    total_steps,
                    identity,
                    best_score,
                    last_validation,
                ),
            )
        weight = torch.tensor([20, 50, 50] * 3, device="mps", dtype=torch.float32).reshape(9, 1, 1)
        started = time.monotonic()
        last_saved = started
        last_status = started - 5
        while step < config["steps_per_trial"]:
            if STOP.is_set() or (RUN / "STOP").exists():
                break
            if shutil.disk_usage(ROOT).free < config["minimum_free_gib"] * 1024**3:
                raise RuntimeError("Free disk space is below the configured minimum")
            batch = [
                make_example(train_bank, train_shapes, rng) for _ in range(config["batch_size"])
            ]
            x = torch.from_numpy(np.stack([example[0] for example in batch])).to("mps")
            y = torch.from_numpy(np.stack([example[1] for example in batch])).to("mps")
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, y, pos_weight=weight
            )
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            step += 1
            total_steps += 1
            if step % config["validate_every_steps"] == 0:
                last_validation = evaluate_model(model, validation, "mps")
                score = float(
                    np.mean(
                        [
                            last_validation[kind][metric]["f1"]
                            for kind in KINDS
                            for metric in ("frame", "note_onset_50ms")
                            if last_validation[kind][metric]["f1"] is not None
                        ]
                    )
                )
                if score > best_score:
                    best_score = score
                    save_checkpoint(
                        MODELS / "best.pt",
                        {
                            "model": model.state_dict(),
                            "settings": settings,
                            "trial": trial,
                            "step": step,
                            "validation": last_validation,
                            "fingerprint": identity,
                            "labels_human_reviewed": False,
                            "selection_metric": "Mean frame and note-onset F1 across three origins",
                        },
                    )
                logger.info("Validation trial=%s step=%s selection_f1=%.4f", trial, step, score)
            if time.monotonic() - last_status >= 5 or step % config["validate_every_steps"] == 0:
                status.update(
                    status="training",
                    updated_at=timestamp(),
                    trial=trial,
                    step=step,
                    steps_per_trial=config["steps_per_trial"],
                    total_steps=total_steps,
                    settings=settings,
                    training_loss=float(loss.detach().cpu()),
                    validation=last_validation,
                    best_synthetic_validation_selection_f1=best_score,
                    elapsed_current_session_seconds=time.monotonic() - started,
                    mps_allocated_bytes=torch.mps.current_allocated_memory(),
                )
                write_json(RUN / "status.json", status)
                last_status = time.monotonic()
            if time.monotonic() - last_saved >= config["checkpoint_every_seconds"]:
                save_checkpoint(
                    latest_path,
                    checkpoint_data(
                        model,
                        optimizer,
                        rng,
                        trial,
                        step,
                        total_steps,
                        identity,
                        best_score,
                        last_validation,
                    ),
                )
                last_saved = time.monotonic()
        save_checkpoint(
            latest_path,
            checkpoint_data(
                model,
                optimizer,
                rng,
                trial,
                step,
                total_steps,
                identity,
                best_score,
                last_validation,
            ),
        )
        if STOP.is_set() or (RUN / "STOP").exists():
            status.update(
                status="stopped", updated_at=timestamp(), step=step, total_steps=total_steps
            )
            write_json(RUN / "status.json", status)
            logger.info("Stopped after saving checkpoint")
            return
        completed = {
            "trial": trial,
            "step": step,
            "total_steps": total_steps,
            "settings": settings,
            "validation": last_validation,
            "external_development": external_development(model),
            "completed_at": timestamp(),
            "labels_human_reviewed": False,
        }
        reports = RUN / "trials"
        reports.mkdir(exist_ok=True)
        write_json(reports / f"{trial:06d}.json", completed)
        logger.info("Completed trial=%s; continuing with a new seed and next configuration", trial)
        trial += 1
        write_json(
            progress_path,
            {
                "next_trial": trial,
                "total_steps": total_steps,
                "best_score": best_score,
                "fingerprint": identity,
            },
        )
        del model, optimizer
        torch.mps.empty_cache()
    status.update(status="stopped", updated_at=timestamp(), total_steps=total_steps)
    write_json(RUN / "status.json", status)


if __name__ == "__main__":
    run()
