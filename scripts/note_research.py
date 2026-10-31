from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import shutil
import signal
import subprocess
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scripts.continuous_research import STOP, request_stop, save_checkpoint, timestamp, write_json
from scripts.factorial_research import trial_plan
from scripts.note_data import development_cases, evaluate, load_records, training_batch
from scripts.note_model import NoteNetwork
from scripts.prepare_note_data import DATA, prepare
from scripts.research_model import ROOT

RUN = ROOT / "runs/note-v2"
MODELS = ROOT / "models/note-v2"
CONFIG = ROOT / "config/note-research.json"


def identity(config_path: Path | None = None) -> str:
    names = [
        config_path or CONFIG,
        DATA / "manifest.json",
        ROOT / "requirements.lock",
        *[
            ROOT / "scripts" / f"{name}.py"
            for name in (
                "note_model",
                "note_data",
                "event_decoder",
                "note_negative_research",
                "note_research",
                "prepare_note_data",
                "research_model",
                "factorial_data",
                "factorial_research",
                "continuous_research",
                "evaluate_notes",
            )
        ],
    ]
    digest = hashlib.sha256()
    for path in names:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def loss_function(
    logits: torch.Tensor, target: torch.Tensor, config: dict[str, Any]
) -> torch.Tensor:
    weights = torch.tensor(config["positive_weights"], device=logits.device).reshape(3, 1, 1)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, target, pos_weight=weights, reduction="none"
    ).mean(dim=(1, 2, 3))
    split = config["foreground_batch_size"]
    return loss[:split].mean() + config["background_loss_weight"] * loss[split:].mean()


def checkpoint(
    model: NoteNetwork,
    optimizer: torch.optim.Optimizer,
    trial: int,
    step: int,
    total: int,
    fingerprint: str,
    validation: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "trial": trial,
        "step": step,
        "total_steps": total,
        "fingerprint": fingerprint,
        "validation": validation,
    }


def summary(config: dict[str, Any], run_dir: Path | None = None) -> None:
    active_run = run_dir or RUN
    rows = [json.loads(p.read_text()) for p in sorted((active_run / "trials").glob("*.json"))]
    arms = [arm["name"] for arm in config["arms"]]
    paired: dict[int, dict[str, Any]] = {}
    for row in rows:
        paired.setdefault(row["seed"], {})[row["arm"]["name"]] = row
    primary = {seed: group for seed, group in paired.items() if seed in config["seeds"]}
    complete = [group for group in primary.values() if set(group) == set(arms)]
    metrics = {}
    for arm in arms:
        metrics[arm] = {
            mode: {
                head: float(
                    np.mean([g[arm]["validation"]["groups"][mode][head]["f1"] for g in complete])
                )
                if complete
                else None
                for head in ("onset", "onset_offset")
            }
            for mode in ("clean", "drive", "bandpass_guitar", "quiet_drive")
        }
    report = {
        "updated_at": timestamp(),
        "completed_trials": len(rows),
        "complete_primary_pairs": len(complete),
        "primary_mean_f1": metrics,
        "all_seed_pairs": sum(set(g) == set(arms) for g in paired.values()),
        "promotion": "No automatic winner, deployment or claim of listening validation",
    }
    if config.get("noise_controls"):
        report["primary_mean_noise_false_notes_per_minute"] = {
            arm: {
                mode: float(
                    np.mean(
                        [
                            g[arm]["validation"]["noise_false_notes_per_minute"][mode]
                            for g in complete
                        ]
                    )
                )
                if complete
                else None
                for mode in ("noise:bandpass", "noise:controlled_wide", "noise:controlled_narrow")
            }
            for arm in arms
        }
        report["primary_mean_onset_recall"] = {
            arm: {
                mode: float(
                    np.mean(
                        [g[arm]["validation"]["groups"][mode]["onset"]["recall"] for g in complete]
                    )
                )
                if complete
                else None
                for mode in ("clean", "drive", "bandpass_guitar", "quiet_drive")
            }
            for arm in arms
        }
    write_json(active_run / "comparison.json", report)


def work(
    logger: logging.Logger,
    config_path: Path | None = None,
    run_dir: Path | None = None,
    models_dir: Path | None = None,
) -> None:
    active_run = run_dir or RUN
    active_models = models_dir or MODELS
    active_config = config_path or CONFIG
    if (active_run / "STOP").exists():
        return
    prepare()
    config = json.loads(active_config.read_text())
    fingerprint = identity(active_config)
    torch.set_num_threads(config["cpu_threads"])
    if not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS is required for this local experiment")
    latest = active_models / "latest.pt"
    restored = (
        torch.load(latest, map_location="cpu", weights_only=True) if latest.exists() else None
    )
    progress_path = active_run / "progress.json"
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    for state in (restored, progress):
        if state and state["fingerprint"] != fingerprint:
            raise RuntimeError("Preserve the old run before changing experiment identity")
    if restored and restored["trial"] < progress.get("next_trial", 0):
        restored = None
    trial = restored["trial"] if restored else progress.get("next_trial", 0)
    total = restored["total_steps"] if restored else progress.get("total_steps", 0)
    train, development = load_records("train"), load_records("development")
    quick = development_cases(development, True, config.get("noise_controls", False))
    full = development_cases(development, False, config.get("noise_controls", False))
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    status: dict[str, Any] = {
        "status": "preparing",
        "updated_at": timestamp(),
        "pid": os.getpid(),
        "device": "mps",
        "source_revision": revision,
        "fingerprint": fingerprint,
        "llm_calls": 0,
        "external_api_calls": 0,
        "effect_origin_implemented": False,
        "continuous_pitch_implemented": False,
        "labels_human_reviewed": False,
        "final_test_run": False,
    }
    if not (active_run / "manifest.json").exists():
        write_json(
            active_run / "manifest.json",
            {
                **status,
                "config": config,
                "train_recordings": [r["id"] for r in train],
                "development_recordings": [r["id"] for r in development],
                "source_manifest": str(DATA / "manifest.json"),
                "fairness": (
                    "Equal parameters, initialization and foreground draws per paired seed; "
                    "negative filters differ only in the negative-band experiment"
                ),
                "scope": "First stage: performed discrete notes in clean and nonlinear drive audio",
                "targets": "Nearest semitone proxy; original float pitches and contours preserved",
                "decoding": "Merge probabilities on the absolute hop grid, then decode once",
                "label_status": "Source annotations algorithmically checked, not human-reviewed",
            },
        )
    step = 0
    while not STOP.is_set() and not (active_run / "STOP").exists():
        plan = trial_plan(trial, config)
        training_config = {
            **config,
            "matched_noise_filter": plan["arm"].get("matched_noise_filter", False),
        }
        torch.manual_seed(plan["seed"])
        model = NoteNetwork(plan["arm"]["dilations"], config["width"]).to("mps")
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
        step, validation = 0, None
        if restored:
            model.load_state_dict(restored["model"])
            optimizer.load_state_dict(restored["optimizer"])
            torch.set_rng_state(restored["torch_rng"])
            step, validation = restored["step"], restored["validation"]
            restored = None

        save_checkpoint(
            latest, checkpoint(model, optimizer, trial, step, total, fingerprint, validation)
        )
        saved, updated = time.monotonic(), 0.0
        while (
            step < config["steps_per_trial"]
            and not STOP.is_set()
            and not (active_run / "STOP").exists()
        ):
            if shutil.disk_usage(ROOT).free < config["minimum_free_gib"] * 1024**3:
                raise RuntimeError("Free disk space is below the configured minimum")
            model.train()
            x, y = training_batch(train, plan["seed"], step, training_config)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(
                model(torch.from_numpy(x).to("mps")), torch.from_numpy(y).to("mps"), config
            )
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Nonfinite note model loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            optimizer.step()
            step, total = step + 1, total + 1
            if step % config["quick_evaluation_interval"] == 0:
                status.update(status="evaluating_quick", updated_at=timestamp())
                write_json(active_run / "status.json", status)
                validation = evaluate(model, quick, "mps", config.get("candidate_decoder"))
                write_json(
                    active_run / "latest-development.json",
                    {"trial": trial, "step": step, **validation},
                )
                logger.info("Quick evaluation trial=%s step=%s", trial, step)
            if time.monotonic() - updated >= 5:
                status.update(
                    status="training",
                    updated_at=timestamp(),
                    trial=trial,
                    **plan,
                    step=step,
                    steps_per_trial=config["steps_per_trial"],
                    total_steps=total,
                    loss=float(loss.detach().cpu()),
                    validation=validation,
                )
                write_json(active_run / "status.json", status)
                updated = time.monotonic()
            if time.monotonic() - saved >= config["checkpoint_interval_seconds"]:
                save_checkpoint(
                    latest,
                    checkpoint(model, optimizer, trial, step, total, fingerprint, validation),
                )
                saved = time.monotonic()
        save_checkpoint(
            latest, checkpoint(model, optimizer, trial, step, total, fingerprint, validation)
        )
        if STOP.is_set() or (active_run / "STOP").exists():
            break
        status.update(status="evaluating_full", updated_at=timestamp())
        write_json(active_run / "status.json", status)
        report = {
            "trial": trial,
            **plan,
            "fingerprint": fingerprint,
            "validation": evaluate(model, full, "mps", config.get("candidate_decoder")),
            "completed_at": timestamp(),
        }
        write_json(active_run / "trials" / f"{trial:06d}.json", report)
        artifact = {"model": model.state_dict(), "report": report}
        save_checkpoint(active_models / f"latest-{plan['arm']['name']}.pt", artifact)
        if plan["block"] == 0:
            save_checkpoint(active_models / f"primary-{trial:02d}.pt", artifact)
        summary(config, active_run)
        trial += 1
        write_json(
            progress_path, {"next_trial": trial, "total_steps": total, "fingerprint": fingerprint}
        )
        logger.info("Completed trial=%s; continuing paired seed replication", trial - 1)
        del model, optimizer
        torch.mps.empty_cache()
    status.update(status="stopped", updated_at=timestamp(), step=step, total_steps=total)
    write_json(active_run / "status.json", status)


def run(
    config_path: Path | None = None,
    run_dir: Path | None = None,
    models_dir: Path | None = None,
) -> None:
    active_run = run_dir or RUN
    active_models = models_dir or MODELS
    active_run.mkdir(parents=True, exist_ok=True)
    (active_run / "trials").mkdir(exist_ok=True)
    active_models.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("note_research")
    logger.setLevel(logging.INFO)
    handler = RotatingFileHandler(active_run / "worker.log", maxBytes=5_000_000, backupCount=3)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    with (active_run / "worker.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM, request_stop)
        signal.signal(signal.SIGINT, request_stop)
        try:
            work(logger, config_path, active_run, active_models)
        except Exception:
            logger.exception("Note worker failed")
            write_json(
                active_run / "status.json",
                {"status": "error", "updated_at": timestamp(), "pid": os.getpid()},
            )
            raise


if __name__ == "__main__":
    run()
