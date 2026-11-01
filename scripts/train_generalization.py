from __future__ import annotations

import hashlib
import json
import os
import stat
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from scripts.continuous_research import timestamp, write_json
from scripts.evaluate_notes import score_notes
from scripts.event_decoder import decode_events
from scripts.factorial_data import counts_metric
from scripts.note_data import development_cases, load_records, training_batch
from scripts.note_model import NoteNetwork, decode_notes, note_targets, predict_recording
from scripts.note_negative_research import CONFIG, MODELS
from scripts.prepare_note_data import DATA, prepare
from scripts.research_model import HOP, ROOT, SR

RUN = ROOT / "runs/train-generalization-v1"
SEEN_STEPS = (0, 500, 1000, 1500, 2000, 2500, 2999)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pitch_coverage(cohorts: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    counts = {
        split: Counter(round(n["midi_pitch"]) for row in records for n in row["notes"])
        for split, records in cohorts.items()
    }
    return {
        "notes_by_pitch": {split: dict(values) for split, values in counts.items()},
        "unseen_development_notes": sum(
            count for pitch, count in counts["development"].items() if pitch not in counts["train"]
        ),
        "development_notes": sum(counts["development"].values()),
        "limit": "Pitch counts alone do not isolate player, timbre, style or label-quality effects",
    }


def inventory(root: Path) -> dict[str, Any]:
    categories: dict[str, dict[str, int]] = {}
    symlinks = 0
    for current, directories, filenames in os.walk(root, followlinks=False):
        parent = Path(current)
        for name in directories.copy():
            if (parent / name).is_symlink():
                directories.remove(name)
                symlinks += 1
        for name in filenames:
            path = parent / name
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode):
                symlinks += 1
                continue
            if not stat.S_ISREG(info.st_mode):
                continue
            parts = path.relative_to(root).parts
            category = parts[0] if len(parts) > 1 else "root_files"
            row = categories.setdefault(category, {"files": 0, "logical_bytes": 0})
            row["files"] += 1
            row["logical_bytes"] += info.st_size
    return {
        "created_at": timestamp(),
        "root": str(root),
        "categories": categories,
        "regular_files": sum(v["files"] for v in categories.values()),
        "logical_bytes": sum(v["logical_bytes"] for v in categories.values()),
        "symlinks_not_followed": symlinks,
        "size_definition": "File lengths; APFS sharing and linked targets excluded",
    }


def cell_counts(probability: NDArray[np.float32], target: NDArray[np.float32]) -> list[int]:
    active = probability >= 0.5
    truth = target > 0.5
    return [int(np.sum(active & truth)), int(np.sum(active & ~truth)), int(np.sum(~active & truth))]


def note_scores(reference: list[dict[str, Any]], estimate: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "onset": score_notes(reference, estimate, 0.05, False),
        "onset_offset": score_notes(reference, estimate, 0.05, True),
    }


def summarize_cases(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups = {}
    for mode in sorted({r["mode"] for r in rows}):
        selected = [r for r in rows if r["mode"] == mode]
        group: dict[str, Any] = {}
        for decoder in ("original", "candidate"):
            group[decoder] = {}
            for head in ("onset", "onset_offset"):
                values = [
                    sum(r[decoder][head][name] for r in selected)
                    for name in ("matched_notes", "false_positives", "false_negatives")
                ]
                group[decoder][head] = counts_metric(values) | {
                    "macro_recording_f1": float(
                        np.mean([r[decoder][head]["f1"] for r in selected])
                    ),
                }
        group["frame_cells"] = counts_metric(
            [sum(r["frame_cells"][i] for r in selected) for i in range(3)]
        )
        groups[mode] = group
    return groups


def score_recordings(
    model: NoteNetwork, records: list[dict[str, Any]], candidate: dict[str, float], label: str
) -> dict[str, Any]:
    cases = [c for c in development_cases(records, False) if not c["mode"].startswith("noise:")]
    rows = []
    for index, case in enumerate(cases):
        duration = len(case["wave"]) / SR
        probability = predict_recording(model, case["wave"], "mps")
        target = note_targets(case["notes"], 0, probability.shape[-1])
        rows.append(
            {
                "id": case["id"],
                "mode": case["mode"],
                "original": note_scores(case["notes"], decode_notes(probability, duration)),
                "candidate": note_scores(
                    case["notes"], decode_events(probability, duration, **candidate)
                ),
                "frame_cells": cell_counts(probability[0], target[0]),
            }
        )
        write_json(
            RUN / "status.json",
            {
                "status": "recordings",
                "updated_at": timestamp(),
                "cohort": label,
                "case": index + 1,
                "cases": len(cases),
            },
        )
    return {"groups": summarize_cases(rows), "cases": rows}


def score_training_windows(
    model: NoteNetwork, records: list[dict[str, Any]], seed: int, config: dict[str, Any]
) -> dict[str, Any]:
    cells = np.zeros((3, 3), dtype=np.int64)
    fg_loss, bg_loss = [], []
    proxy: dict[str, Counter[str]] = {key: Counter() for key in ("onset", "onset_offset")}
    foregrounds = config["foreground_batch_size"]
    weight = torch.tensor(config["positive_weights"], device="mps").reshape(3, 1, 1)
    model.eval()
    with torch.no_grad():
        for step in SEEN_STEPS:
            x, y = training_batch(records, seed, step, config)
            logits = model(torch.from_numpy(x).to("mps"))
            losses = (
                torch.nn.functional.binary_cross_entropy_with_logits(
                    logits, torch.from_numpy(y).to("mps"), pos_weight=weight, reduction="none"
                )
                .mean(dim=(1, 2, 3))
                .cpu()
                .numpy()
            )
            fg_loss.append(float(losses[:foregrounds].mean()))
            bg_loss.append(float(losses[foregrounds:].mean()))
            probability = logits.sigmoid().cpu().numpy()
            for index in range(foregrounds):
                for head in range(3):
                    cells[head] += cell_counts(probability[index, head], y[index, head])
                duration = (x.shape[-1] - 1) * HOP / SR
                reference = decode_notes(y[index], duration)
                estimate = decode_notes(probability[index], duration)
                for head_name, score in note_scores(reference, estimate).items():
                    proxy[head_name].update(
                        {
                            k: score[k]
                            for k in ("matched_notes", "false_positives", "false_negatives")
                        }
                    )
    return {
        "batch_steps": list(SEEN_STEPS),
        "foreground_windows": len(SEEN_STEPS) * foregrounds,
        "foreground_weighted_bce": float(np.mean(fg_loss)),
        "background_weighted_bce": float(np.mean(bg_loss)),
        "cells": {
            name: counts_metric(value.tolist())
            for name, value in zip(("frame", "onset", "offset"), cells, strict=True)
        },
        "target_map_note_proxy": {
            head: counts_metric(
                [value[k] for k in ("matched_notes", "false_positives", "false_negatives")]
            )
            for head, value in proxy.items()
        },
        "proxy_limit": "Notes reconstructed from quantized target maps, not raw source-note labels",
        "cell_limit": "Threshold 0.5; soft target neighbors excluded from positives",
    }


def aggregate_models(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for arm in sorted({r["arm"] for r in rows}):
        models = [r for r in rows if r["arm"] == arm]
        result[arm] = {}
        for split in ("train", "development"):
            full: dict[str, Any] = {}
            for mode in ("clean", "drive", "bandpass_guitar", "quiet_drive"):
                full[mode] = {
                    decoder: {
                        head: {
                            metric: float(
                                np.mean(
                                    [
                                        m["recordings"][split]["groups"][mode][decoder][head][
                                            metric
                                        ]
                                        for m in models
                                    ]
                                )
                            )
                            for metric in ("f1", "precision", "recall", "macro_recording_f1")
                        }
                        for head in ("onset", "onset_offset")
                    }
                    for decoder in ("original", "candidate")
                }
                full[mode]["frame_cell_f1"] = float(
                    np.mean(
                        [
                            m["recordings"][split]["groups"][mode]["frame_cells"]["f1"]
                            for m in models
                        ]
                    )
                )
            windows = {
                key: float(np.mean([m["windows"][split][key] for m in models]))
                for key in ("foreground_weighted_bce", "background_weighted_bce")
            }
            windows["frame_cell_f1"] = float(
                np.mean([m["windows"][split]["cells"]["frame"]["f1"] for m in models])
            )
            windows["target_map_onset_f1"] = float(
                np.mean(
                    [m["windows"][split]["target_map_note_proxy"]["onset"]["f1"] for m in models]
                )
            )
            result[arm][split] = {"recordings": full, "windows": windows}
    return result


def run() -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    if not (DATA / "manifest.json").exists():
        raise FileNotFoundError("Prepared GuitarSet source data is required")
    prepare()
    torch.set_num_threads(4)
    config = json.loads(CONFIG.read_text())
    cohorts = {split: load_records(split) for split in ("train", "development")}
    paths = sorted(MODELS.glob("primary-*.pt"))
    if len(paths) != len(config["arms"]) * len(config["seeds"]):
        raise ValueError("The complete frozen primary model block is required")
    results = []
    for path in paths:
        state = torch.load(path, map_location="cpu", weights_only=True)
        arm = state["report"]["arm"]
        seed = state["report"]["seed"]
        model = NoteNetwork(arm["dilations"], config["width"]).to("mps")
        model.load_state_dict(state["model"])
        row: dict[str, Any] = {
            "model": path.name,
            "model_sha256": digest(path),
            "arm": arm["name"],
            "seed": seed,
            "windows": {},
            "recordings": {},
        }
        for split, records in cohorts.items():
            row["windows"][split] = score_training_windows(
                model, records, seed, config | {"matched_noise_filter": arm["matched_noise_filter"]}
            )
            row["recordings"][split] = score_recordings(
                model, records, config["candidate_decoder"], f"{path.name}:{split}"
            )
        results.append(row)
        print(f"Evaluated {path.name}: train and development", flush=True)
        del model
        torch.mps.empty_cache()
    report = {
        "created_at": timestamp(),
        "source_manifest_sha256": digest(DATA / "manifest.json"),
        "analysis_source_sha256": digest(Path(__file__)),
        "cohorts": {split: [r["id"] for r in records] for split, records in cohorts.items()},
        "pitch_coverage": pitch_coverage(cohorts),
        "models": results,
        "summary": aggregate_models(results),
        "inventory": inventory(ROOT),
        "limits": "Training-fit diagnostic; source labels unreviewed; no independent final test",
        "seen_window_scope": "Exact seed/step training draws; development uses matched redraws",
        "storage_policy": "Save metrics only; no audio, probability arrays or checkpoint copies",
    }
    write_json(RUN / "report.json", report)
    write_json(
        RUN / "status.json",
        {"status": "complete", "updated_at": timestamp(), "models": len(results)},
    )
    print(json.dumps(report["summary"]), flush=True)


if __name__ == "__main__":
    run()
