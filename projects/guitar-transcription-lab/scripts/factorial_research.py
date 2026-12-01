from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scripts.continuous_research import (
    MODELS,
    RUN,
    STOP,
    run,
    save_checkpoint,
    timestamp,
    write_json,
)
from scripts.factorial_data import (
    alignment_audit,
    external_cases,
    score_cases,
    score_external,
    training_batch,
    validation_cases,
)
from scripts.research_model import ROOT, PitchNetwork, chord_shapes, load_bank


def trial_plan(trial: int, config: dict[str, Any]) -> dict[str, Any]:
    size = len(config["arms"]) * len(config["seeds"])
    block, position = divmod(trial, size)
    seed_index, arm_index = divmod(position, len(config["arms"]))
    return {
        "block": block,
        "seed": config["seeds"][seed_index] + block * config["replication_seed_stride"],
        "arm": config["arms"][arm_index],
        "position_in_block": position + 1,
        "trials_per_block": size,
    }


def factorial_loss(
    logits: torch.Tensor, target: torch.Tensor, negative_training: bool, config: dict[str, Any]
) -> torch.Tensor:
    weight = torch.tensor(
        config["positive_weights"] * 3, device=logits.device, dtype=logits.dtype
    ).reshape(9, 1, 1)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, target, pos_weight=weight, reduction="none"
    ).mean(dim=(1, 2, 3))
    split = config["foreground_batch_size"]
    result = loss[:split].mean()
    if negative_training:
        result = result + config["background_loss_weight"] * loss[split:].mean()
    return result


def identity(config_path: Path) -> str:
    digest = hashlib.sha256(config_path.read_bytes())
    files = [
        "requirements.lock",
        "scripts/research_model.py",
        "scripts/factorial_data.py",
        "scripts/factorial_research.py",
        "scripts/continuous_research.py",
        "scripts/midi_to_notes.py",
        "scripts/evaluate_notes.py",
        "data/continuous-v1/train_p1.npz",
        "data/continuous-v1/validation_p2.npz",
        "data/continuous-v1/banks.json",
        "data/continuous-v1/P3_music/midi/midi_01.mid",
        "data/continuous-v1/P3_music/audio/directinput/directinput_01.wav",
        "data/continuous-v1/P3_music/audio/micamp/micamp_01.wav",
    ]
    for name in files:
        with (ROOT / name).open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def checkpoint(
    model: PitchNetwork,
    optimizer: torch.optim.Optimizer,
    trial: int,
    step: int,
    total_steps: int,
    fingerprint: str,
    validation: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "trial": trial,
        "step": step,
        "total_steps": total_steps,
        "fingerprint": fingerprint,
        "last_validation": validation,
    }


def trial_scalars(row: dict[str, Any]) -> dict[str, float]:
    validation = row["validation"]
    return {
        "noise_false_notes_per_minute": validation["noise"]["false_notes_per_minute"],
        "quiet_performed_recall": validation["notes"]["quiet"]["performed"]["recall"],
        "quiet_performed_f1": validation["notes"]["quiet"]["performed"]["f1"],
        "external_amp_note_f1": row["external_development"]["sources"]["micamp"]["50"]["f1"],
        "external_amp_note_recall": row["external_development"]["sources"]["micamp"]["50"][
            "recall"
        ],
    }


def aggregate(rows: list[dict[str, Any]], arms: list[str]) -> dict[str, Any]:
    seeds: dict[int, dict[str, Any]] = {}
    for row in rows:
        seeds.setdefault(row["seed"], {})[row["arm"]["name"]] = trial_scalars(row)
    paired = [group for group in seeds.values() if set(group) == set(arms)]
    if not paired:
        return {"complete_paired_seeds": 0}
    metrics = list(paired[0][arms[0]])

    def stats(values: list[float]) -> dict[str, Any]:
        return {
            "mean": float(np.mean(values)),
            "standard_deviation": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            "n": len(values),
        }

    return {
        "complete_paired_seeds": len(paired),
        "arms": {
            arm: {key: stats([group[arm][key] for group in paired]) for key in metrics}
            for arm in arms
        },
        "paired_effects": {
            key: {
                "noise_main_effect": stats(
                    [
                        ((g[arms[1]][key] - g[arms[0]][key]) + (g[arms[3]][key] - g[arms[2]][key]))
                        / 2
                        for g in paired
                    ]
                ),
                "level_main_effect": stats(
                    [
                        ((g[arms[2]][key] - g[arms[0]][key]) + (g[arms[3]][key] - g[arms[1]][key]))
                        / 2
                        for g in paired
                    ]
                ),
                "interaction": stats(
                    [
                        g[arms[3]][key] - g[arms[2]][key] - g[arms[1]][key] + g[arms[0]][key]
                        for g in paired
                    ]
                ),
            }
            for key in metrics
        },
    }


def update_summary(config: dict[str, Any]) -> None:
    rows = [json.loads(path.read_text()) for path in sorted((RUN / "trials").glob("*.json"))]
    arms = [arm["name"] for arm in config["arms"]]
    write_json(
        RUN / "comparison.json",
        {
            "updated_at": timestamp(),
            "completed_trials": len(rows),
            "primary_block": aggregate([r for r in rows if r["block"] == 0], arms),
            "all_completed_pairs": aggregate(rows, arms),
            "limits": "Paired descriptive statistics; source MIDI unreviewed; no listening review",
            "promotion": "No automatic winner or promotion from synthetic scores",
        },
    )


def work(logger: logging.Logger) -> None:
    if (RUN / "STOP").exists():
        write_json(RUN / "status.json", {"status": "stopped", "updated_at": timestamp()})
        return
    config_path = ROOT / "config/factorial-research.json"
    config = json.loads(config_path.read_text())
    fingerprint = identity(config_path)
    torch.set_num_threads(config["cpu_threads"])
    if not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS is required for this local worker")
    status: dict[str, Any] = {
        "status": "preparing_validation",
        "updated_at": timestamp(),
        "pid": os.getpid(),
        "device": "mps",
        "experiment": config["experiment"],
        "source_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "data_config_fingerprint": fingerprint,
        "llm_calls": 0,
        "external_api_calls": 0,
        "labels_human_reviewed": False,
        "continuous_pitch_implemented": False,
        "final_test_run": False,
    }
    write_json(RUN / "status.json", status)
    latest_path = MODELS / "latest.pt"
    restored = (
        torch.load(latest_path, map_location="cpu", weights_only=True)
        if latest_path.exists()
        else None
    )
    progress_path = RUN / "progress.json"
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    if any(state and state["fingerprint"] != fingerprint for state in (restored, progress)):
        raise RuntimeError(
            "Experiment identity changed; preserve the current run before restarting"
        )
    if restored and restored["trial"] < progress.get("next_trial", 0):
        restored = None
    trial = restored["trial"] if restored else progress.get("next_trial", 0)
    total_steps = restored["total_steps"] if restored else progress.get("total_steps", 0)
    bank = load_bank(ROOT / "data/continuous-v1/train_p1.npz")
    shapes = chord_shapes(bank)
    validation = validation_cases(config)
    quick = [c for c in validation if c.get("gain_db") in (0, -36)]
    quick.extend([c for c in validation if "noise_type" in c][:8])
    external, reference = external_cases()
    if not (RUN / "manifest.json").exists():
        alignment = alignment_audit(reference)
        write_json(
            RUN / "manifest.json",
            {
                "created_at": timestamp(),
                "config": config,
                "fingerprint": fingerprint,
                "initial_source_revision": status["source_revision"],
                "runtime": {"torch": torch.__version__, "numpy": np.__version__},
                "alignment": alignment,
                "foreground_cases": sum("noise_type" not in c for c in validation),
                "background_cases": sum("noise_type" in c for c in validation),
                "split": "P1 trains; P2 validates; P3 music01 develops; music02 reserved",
                "level_feature": "Two spectral channels plus frame RMS dBFS; disabled is zero",
                "fairness": (
                    "Same eight foregrounds and two backgrounds per step in every arm. "
                    "Background loss is masked when disabled. All arms share gain augmentation."
                ),
                "batch_seed": "SeedSequence([model_seed, step, stream]); streams 0, 1, 2",
            },
        )
    logger.info(
        "Starting factorial worker pid=%s trial=%s total_steps=%s", os.getpid(), trial, total_steps
    )
    while not STOP.is_set() and not (RUN / "STOP").exists():
        plan = trial_plan(trial, config)
        arm = plan["arm"]
        seed = plan["seed"]
        torch.manual_seed(seed)
        model = PitchNetwork(config["width"], input_channels=3).to("mps")
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
        step = 0
        last_validation = None
        if restored:
            model.load_state_dict(restored["model"])
            optimizer.load_state_dict(restored["optimizer"])
            torch.set_rng_state(restored["torch_rng"])
            step, last_validation = restored["step"], restored["last_validation"]
            restored = None
        last_saved = time.monotonic()
        last_status = last_saved - 5
        save_checkpoint(
            latest_path,
            checkpoint(model, optimizer, trial, step, total_steps, fingerprint, last_validation),
        )
        while step < config["steps_per_trial"]:
            if STOP.is_set() or (RUN / "STOP").exists():
                break
            if shutil.disk_usage(ROOT).free < config["minimum_free_gib"] * 1024**3:
                raise RuntimeError("Free disk space is below the configured minimum")
            model.train()
            x, y = training_batch(bank, shapes, seed, step, arm["level_channel"], config)
            optimizer.zero_grad(set_to_none=True)
            loss = factorial_loss(
                model(torch.from_numpy(x).to("mps")),
                torch.from_numpy(y).to("mps"),
                arm["negative_training"],
                config,
            )
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Nonfinite factorial loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            step += 1
            total_steps += 1
            if step % config["validate_every_steps"] == 0:
                last_validation = score_cases(model, quick, arm["level_channel"])
                logger.info(
                    "Validation trial=%s arm=%s seed=%s step=%s", trial, arm["name"], seed, step
                )
            if time.monotonic() - last_status >= 5 or step % config["validate_every_steps"] == 0:
                status.update(
                    status="training",
                    updated_at=timestamp(),
                    trial=trial,
                    block=plan["block"],
                    seed=seed,
                    arm=arm,
                    position_in_block=plan["position_in_block"],
                    trials_per_block=plan["trials_per_block"],
                    step=step,
                    steps_per_trial=config["steps_per_trial"],
                    total_steps=total_steps,
                    training_loss=float(loss.detach().cpu()),
                    validation=last_validation,
                )
                write_json(RUN / "status.json", status)
                last_status = time.monotonic()
            if time.monotonic() - last_saved >= config["checkpoint_every_seconds"]:
                save_checkpoint(
                    latest_path,
                    checkpoint(
                        model, optimizer, trial, step, total_steps, fingerprint, last_validation
                    ),
                )
                last_saved = time.monotonic()
        save_checkpoint(
            latest_path,
            checkpoint(model, optimizer, trial, step, total_steps, fingerprint, last_validation),
        )
        if STOP.is_set() or (RUN / "STOP").exists():
            status.update(
                status="stopped", updated_at=timestamp(), step=step, total_steps=total_steps
            )
            write_json(RUN / "status.json", status)
            return
        status.update(
            status="evaluating", updated_at=timestamp(), step=step, total_steps=total_steps
        )
        write_json(RUN / "status.json", status)
        completed = {
            "trial": trial,
            "step": step,
            **plan,
            "total_steps": total_steps,
            "fingerprint": fingerprint,
            "validation": score_cases(model, validation, arm["level_channel"]),
            "external_development": score_external(
                model, external, reference, arm["level_channel"]
            ),
            "completed_at": timestamp(),
            "labels_human_reviewed": False,
        }
        reports = RUN / "trials"
        reports.mkdir(exist_ok=True)
        write_json(reports / f"{trial:06d}.json", completed)
        save_checkpoint(
            MODELS / f"latest-{arm['name']}.pt",
            {
                "model": model.state_dict(),
                "report": completed,
            },
        )
        if plan["block"] == 0:
            save_checkpoint(
                MODELS / f"primary-{trial:02d}.pt",
                {
                    "model": model.state_dict(),
                    "report": completed,
                },
            )
        update_summary(config)
        trial += 1
        write_json(
            progress_path,
            {"next_trial": trial, "total_steps": total_steps, "fingerprint": fingerprint},
        )
        logger.info("Completed factorial trial=%s; continuing paired replication", trial - 1)
        del model, optimizer
        torch.mps.empty_cache()
    status.update(status="stopped", updated_at=timestamp(), total_steps=total_steps)
    write_json(RUN / "status.json", status)


if __name__ == "__main__":
    run(work)
