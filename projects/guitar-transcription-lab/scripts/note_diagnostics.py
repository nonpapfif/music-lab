from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import mir_eval.transcription
import numpy as np
import torch
from numpy.typing import NDArray
from scipy.signal import find_peaks

from scripts.continuous_research import timestamp, write_json
from scripts.evaluate_notes import note_arrays, score_notes
from scripts.event_decoder import decode_events
from scripts.factorial_data import counts_metric
from scripts.note_data import bandpass, development_cases, load_records
from scripts.note_model import NoteNetwork, NoteRows, decode_notes, note_targets, predict_recording
from scripts.research_model import HOP, LOW, PITCHES, ROOT, SR

RUN = ROOT / "runs/note-diagnostic-v1"
GRID = [(frame, onset) for frame in (0.5, 0.7, 0.9) for onset in (0.2, 0.4, 0.6, 0.8, 0.95)]


def digest_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cases() -> list[dict[str, Any]]:
    result = development_cases(load_records("development"), False)
    for row in result:
        row["partition"] = "calibration" if row["id"].startswith("04_BN2") else "audit"
        if row["mode"].startswith("noise:"):
            row["partition"] = "legacy_noise"
    for partition, seeds in (
        ("calibration_noise", range(90101, 90105)),
        ("audit_noise", range(90201, 90209)),
    ):
        for seed in seeds:
            rng = np.random.default_rng(seed)
            white = rng.normal(size=4 * SR).astype(np.float32)
            for high, mode in ((5000, "wide"), (2200, "narrow")):
                audio = bandpass(white, 700, high)
                rms = max(float(np.sqrt(np.mean(audio**2))), 1e-12)
                audio *= 10 ** (-55 / 20) / rms
                result.append(
                    {
                        "id": f"{seed}-{mode}",
                        "mode": f"matched_noise:{mode}",
                        "partition": partition,
                        "wave": audio,
                        "notes": [],
                    }
                )
    return result


def cached_prediction(
    model: NoteNetwork, model_hash: str, case: dict[str, Any], source_hash: str
) -> NDArray[np.float32]:
    audio_hash = hashlib.sha256(case["wave"].tobytes()).hexdigest()
    key = hashlib.sha256((model_hash + audio_hash + source_hash).encode()).hexdigest()
    path = RUN / "cache" / f"{key}.npz"
    if path.exists():
        with np.load(path) as archive:
            return archive["probability"].copy()
    probability = predict_recording(model, case["wave"], "mps")
    np.savez_compressed(path, probability=probability)
    return probability


def metrics(reference: NoteRows, estimate: NoteRows) -> dict[str, Any]:
    return {
        "onset": score_notes(reference, estimate, 0.05, False),
        "onset_offset": score_notes(reference, estimate, 0.05, True),
    }


def attribution(
    reference: NoteRows, estimate: NoteRows, probability: NDArray[np.float32]
) -> dict[str, Any]:
    matches = []
    if reference and estimate:
        ref_intervals, ref_pitches = note_arrays(reference)
        est_intervals, est_pitches = note_arrays(estimate)
        matches = mir_eval.transcription.match_notes(
            ref_intervals,
            ref_pitches,
            est_intervals,
            est_pitches,
            onset_tolerance=0.05,
            pitch_tolerance=50,
            offset_ratio=None,
        )
    matched = {index for _, index in matches}
    attacks = {
        pitch: set(find_peaks(np.pad(probability[1, pitch], (1, 1)), height=0.6)[0] - 1)
        for pitch in range(PITCHES)
    }
    counts: Counter[str] = Counter()
    for index, note in enumerate(estimate):
        pitch = round(note["midi_pitch"]) - LOW
        frame = round(note["start_seconds"] * SR / HOP)
        origin = "onset_peak" if frame in attacks[pitch] else "activity_edge"
        status = "matched" if index in matched else "false_positive"
        counts[f"{status}:{origin}"] += 1
        if index in matched:
            continue
        same = [n for n in reference if abs(n["midi_pitch"] - note["midi_pitch"]) <= 0.5]
        if any(abs(n["start_seconds"] - note["start_seconds"]) <= 0.05 for n in same):
            reason = "competing_reference_onset"
        elif any(
            n["start_seconds"] - 0.05 <= note["start_seconds"] <= n["end_seconds"] + 0.05
            for n in same
        ):
            reason = "inside_or_near_reference_span"
        else:
            reason = "no_reference_pitch_at_time"
        counts[f"false_positive:{reason}"] += 1
    return dict(counts)


def analyze_case(
    case: dict[str, Any], probability: NDArray[np.float32], model_id: str, arm: str
) -> dict[str, Any]:
    duration = len(case["wave"]) / SR
    reference = case["notes"]
    target = note_targets(reference, 0, probability.shape[-1])
    original = decode_notes(probability, duration)
    alternatives = {"current": metrics(reference, original)}
    for frame, onset in GRID:
        name = f"gated-f{frame}-o{onset}"
        alternatives[name] = metrics(reference, decode_events(probability, duration, frame, onset))
    for edge in (0.2, 0.4):
        alternatives[f"supported_edges-{edge}"] = metrics(
            reference, decode_events(probability, duration, edge_threshold=edge)
        )
    for head, name in enumerate(("frame", "onset", "offset")):
        oracle = probability.copy()
        oracle[head] = target[head]
        alternatives[f"oracle_{name}"] = metrics(reference, decode_notes(oracle, duration))
    raw = {}
    for head, name, threshold in ((0, "frame", 0.5), (1, "onset", 0.6), (2, "offset", 0.6)):
        truth = target[head] > 0.5
        prediction = probability[head] >= threshold
        raw[name] = {
            "tp": int(np.sum(prediction & truth)),
            "fp": int(np.sum(prediction & ~truth)),
            "fn": int(np.sum(~prediction & truth)),
            "positive_cells": int(np.sum(prediction)),
            "maximum": float(probability[head].max()),
        }
    return {
        "model": model_id,
        "arm": arm,
        "id": case["id"],
        "mode": case["mode"],
        "partition": case["partition"],
        "duration_seconds": duration,
        "scores": alternatives,
        "attribution": attribution(reference, original, probability),
        "raw_heads": raw,
    }


def aggregate(rows: list[dict[str, Any]], variant: str) -> dict[str, Any]:
    groups: dict[str, dict[str, list[int]]] = {}
    noise_totals: dict[str, list[float]] = {}
    origins: Counter[str] = Counter()
    for row in rows:
        origins.update(row["attribution"])
        if "noise:" in row["mode"]:
            values = noise_totals.setdefault(row["mode"], [0.0, 0.0])
            values[0] += row["scores"][variant]["onset"]["estimated_notes"]
            values[1] += row["duration_seconds"]
            continue
        group = groups.setdefault(row["mode"], {"onset": [0, 0, 0], "onset_offset": [0, 0, 0]})
        for head in group:
            for i, metric in enumerate(("matched_notes", "false_positives", "false_negatives")):
                group[head][i] += row["scores"][variant][head][metric]
    return {
        "groups": {
            mode: {head: counts_metric(v) for head, v in group.items()}
            for mode, group in groups.items()
        },
        "noise": {
            name: {
                "false_notes": int(v[0]),
                "seconds": v[1],
                "false_notes_per_minute": v[0] * 60 / v[1],
            }
            for name, v in noise_totals.items()
        },
        "original_decoder_attribution": dict(origins),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    variants = list(rows[0]["scores"])
    output: dict[str, Any] = {}
    for arm in ("local", "long_context"):
        output[arm] = {}
        for partition in (
            "calibration",
            "audit",
            "legacy_noise",
            "calibration_noise",
            "audit_noise",
        ):
            selected = [r for r in rows if r["arm"] == arm and r["partition"] == partition]
            output[arm][partition] = {name: aggregate(selected, name) for name in variants}
    return output


def run() -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "cache").mkdir(exist_ok=True)
    torch.set_num_threads(4)
    config = json.loads((ROOT / "config/note-research.json").read_text())
    inputs = cases()
    source_hash = hashlib.sha256(
        b"".join(
            (ROOT / "scripts" / name).read_bytes()
            for name in ("note_model.py", "research_model.py", "factorial_data.py")
        )
    ).hexdigest()
    manifest: dict[str, Any] = {
        "created_at": timestamp(),
        "prediction_source_sha256": source_hash,
        "cases": [
            {k: v for k, v in c.items() if k != "wave"}
            | {"audio_sha256": hashlib.sha256(c["wave"].tobytes()).hexdigest()}
            for c in inputs
        ],
        "models": [],
        "selection_scope": "BN2 calibrates; Jazz3/SS1 audit; all are existing development data",
        "label_status": "source annotations not human-reviewed; no independent final test",
    }
    rows = []
    for path in sorted((ROOT / "models/note-v2").glob("primary-*.pt")):
        state = torch.load(path, map_location="cpu", weights_only=True)
        arm = state["report"]["arm"]
        model_hash = digest_file(path)
        manifest["models"].append(
            {"id": path.name, "sha256": model_hash, "seed": state["report"]["seed"], "arm": arm}
        )
        model = NoteNetwork(arm["dilations"], config["width"]).to("mps")
        model.load_state_dict(state["model"])
        for index, case in enumerate(inputs):
            probability = cached_prediction(model, model_hash, case, source_hash)
            rows.append(analyze_case(case, probability, path.name, arm["name"]))
            write_json(
                RUN / "status.json",
                {
                    "status": "analyzing",
                    "updated_at": timestamp(),
                    "model": path.name,
                    "case": index + 1,
                    "cases_per_model": len(inputs),
                },
            )
        write_json(RUN / f"{path.stem}.json", rows[-len(inputs) :])
        print(f"Analyzed {path.name}: {len(inputs)} cases", flush=True)
        del model
        torch.mps.empty_cache()
    write_json(RUN / "manifest.json", manifest)
    write_json(RUN / "summary.json", summarize(rows))
    write_json(
        RUN / "status.json",
        {
            "status": "complete",
            "updated_at": timestamp(),
            "models": len(manifest["models"]),
            "model_cases": len(rows),
        },
    )
    print(f"Completed {len(rows)} model/case analyses", flush=True)


if __name__ == "__main__":
    run()
