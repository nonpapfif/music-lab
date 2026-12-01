from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import logging
import os
import shutil
import signal
import threading
import warnings
from collections import Counter
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import mido
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from scripts.continuous_research import timestamp, write_json
from scripts.evaluate_notes import score_notes
from scripts.factorial_data import factorial_features, input_for_arm
from scripts.prepare_research_data import OPEN_PITCHES
from scripts.research_model import (
    FRAMES,
    KINDS,
    LOW,
    PITCHES,
    ROOT,
    SR,
    PitchNetwork,
    decode,
    targets,
)
from scripts.simulation_cases import Case, Notes, build_cases, event, render

RUN = ROOT / "runs/pre-review-v1"
STOP = threading.Event()
TOLERANCES = (10, 25, 50, 100)


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bench_identity() -> str:
    names = [
        "scripts/pre_review.py",
        "scripts/simulation_cases.py",
        "scripts/research_model.py",
        "scripts/factorial_data.py",
        "scripts/evaluate_notes.py",
        "requirements.lock",
        "data/continuous-v1/validation_p2.npz",
    ]
    hardware = sorted((ROOT / "data/public/pilot-2026-10-31/7044411").rglob("*.wav"))
    return hashlib.sha256(
        (
            "".join(file_hash(ROOT / name) for name in names)
            + "".join(file_hash(p) for p in hardware)
        ).encode()
    ).hexdigest()


def reference(case: Case, kind: int) -> Notes:
    return [
        {k: n[k] for k in ("start_seconds", "end_seconds", "midi_pitch", "kind")}
        for n in case["notes"]
        if n["kind"] == KINDS[kind]
    ]


def predictions(probability: np.ndarray) -> list[Notes]:
    return [
        [{**n, "end_seconds": min(n["end_seconds"], 2.0)} for n in decode(probability, k)]
        for k in range(3)
    ]


def score_case(case: Case, estimated: list[Notes]) -> dict[str, Any]:
    skipped = {"continuous_pitch_unimplemented", "nonidentifiable_origin", "outside_discrete_range"}
    if skipped.intersection(case["flags"]):
        return {
            "status": "unsupported_or_nonidentifiable",
            "predicted_notes": list(map(len, estimated)),
        }
    result: dict[str, Any] = {"status": "scored"}
    for kind, name in enumerate(KINDS):
        if kind != 0 and "effect_origins_unscored" in case["flags"]:
            result[name] = None
            continue
        ref = reference(case, kind)
        result[name] = {
            str(ms): {
                "onset": score_notes(ref, estimated[kind], ms / 1000, False),
                "onset_offset": score_notes(ref, estimated[kind], ms / 1000, True)
                if "right_censored" not in case["flags"]
                else None,
            }
            for ms in TOLERANCES
        }
    return result


def oracle_case(case: Case) -> dict[str, Any]:
    forbidden = {
        "continuous_pitch_unimplemented",
        "nonidentifiable_origin",
        "outside_discrete_range",
        "fractional_pitch",
    }
    if forbidden.intersection(case["flags"]):
        return {"status": "not_representable_as_unique_discrete_target"}
    outside = [n["midi_pitch"] for n in case["notes"] if not LOW <= n["midi_pitch"] < LOW + PITCHES]
    if outside:
        return {"status": "target_pitch_outside_native_range", "pitches": outside}
    notes = [
        (n["start_seconds"], n["end_seconds"], int(n["midi_pitch"]), KINDS.index(n["kind"]))
        for n in case["notes"]
    ]
    return score_case(case, predictions(targets(notes)))


def add_scores(groups: dict, group: str, score: dict[str, Any]) -> None:
    if score["status"] != "scored":
        return
    for name in KINDS:
        if score.get(name) is None:
            continue
        for tolerance in map(str, TOLERANCES):
            for metric in ("onset", "onset_offset"):
                row = score[name][tolerance][metric]
                if row is None:
                    continue
                key = f"{name}:{tolerance}:{metric}"
                aggregate = groups.setdefault(group, {}).setdefault(key, [0, 0, 0])
                for index, field in enumerate(
                    ("matched_notes", "false_positives", "false_negatives")
                ):
                    aggregate[index] += row[field]


def counts_report(groups: dict) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for group, entries in groups.items():
        result[group] = {}
        for key, (tp, fp, fn) in entries.items():
            result[group][key] = {
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": tp / (tp + fp) if tp + fp else None,
                "recall": tp / (tp + fn) if tp + fn else None,
                "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
            }
    return result


def curve_proxy(case: Case, probability: np.ndarray) -> dict[str, Any]:
    active = case["curve_active"]
    prediction = probability[0] >= 0.5
    counts = prediction[:, active].sum(axis=0)
    truth = case["curve_midi"][active]
    distances = np.abs(np.arange(LOW, LOW + PITCHES)[:, None] - truth[None]) * 100
    nearest = np.min(np.where(prediction[:, active], distances, np.inf), axis=0)
    finite = nearest[np.isfinite(nearest)]
    return {
        "status": "continuous_output_unimplemented",
        "proxy": "Optimistic nearest active discrete pitch; not a continuous transcription score",
        "active_frames": int(active.sum()),
        "missing_frames": int(np.sum(counts == 0)),
        "multiple_pitch_frames": int(np.sum(counts > 1)),
        "nearest_pitch_median_cents_when_present": float(np.median(finite))
        if len(finite)
        else None,
        "ideal_semitone_quantization_median_cents": float(
            np.median(np.abs(truth - np.round(truth)) * 100)
        ),
    }


def feature_contract() -> dict[str, Any]:
    result = {}
    for name, wave in {
        "empty": np.zeros(0, dtype=np.float32),
        "short_100ms": np.zeros(SR // 10, dtype=np.float32),
        "short_300ms": np.zeros(3 * SR // 10, dtype=np.float32),
        "nan": np.full(2 * SR, np.nan, dtype=np.float32),
        "infinity": np.full(2 * SR, np.inf, dtype=np.float32),
    }.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                x = factorial_features(wave, True)
                result[name] = {
                    "status": "accepted",
                    "shape": list(x.shape),
                    "finite": bool(np.isfinite(x).all()),
                }
            except (ValueError, IndexError, FloatingPointError) as error:
                result[name] = {
                    "status": "rejected",
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            result[name]["warnings"] = [str(w.message) for w in caught]
    return result


def hardware_fixtures() -> list[Case]:
    root = ROOT / "data/public/pilot-2026-10-31/7044411"
    cases = []
    for effect in ("Clean", "RAT", "Digital Delay"):
        for string in range(1, 7):
            path = root / effect / "Bridge" / f"{string}-0.wav"
            audio, rate = sf.read(path, dtype="float32", always_2d=True)
            audio = resample_poly(audio, SR, rate, axis=0).astype(np.float32)
            cases.append(
                {
                    "x": factorial_features(audio, True),
                    "effect": effect,
                    "expected_pitch": OPEN_PITCHES[string],
                    "source": str(path.relative_to(ROOT)),
                    "sha256": file_hash(path),
                }
            )
    return cases


def hardware_check(model: PitchNetwork, fixtures: list[Case], level: bool) -> list[dict[str, Any]]:
    result = []
    with torch.no_grad():
        for case in fixtures:
            x = input_for_arm(case["x"], level)
            probability = model(torch.from_numpy(x[None]).to("mps")).sigmoid().cpu().numpy()[0]
            notes = decode(probability, 0)
            histogram = Counter(int(n["midi_pitch"]) for n in notes)
            result.append(
                {
                    "source": case["source"],
                    "effect": case["effect"],
                    "expected_pitch": case["expected_pitch"],
                    "expected_pitch_present": case["expected_pitch"] in histogram,
                    "performed_pitch_histogram": dict(histogram),
                    "limits": "Published open-string pitch only; onset and offset not reviewed",
                }
            )
    return result


def prepare() -> tuple[list[Case], list[np.ndarray], list[Case], str]:
    fingerprint = bench_identity()
    manifest_path = RUN / "manifest.json"
    if (
        manifest_path.exists()
        and json.loads(manifest_path.read_text())["fingerprint"] != fingerprint
    ):
        raise RuntimeError(
            "Simulation code or data changed; preserve this run before starting a new version"
        )
    cases = build_cases()
    features = []
    oracle_groups: dict = {}
    oracle_failures = []
    metadata = []
    for case in cases:
        if STOP.is_set():
            raise InterruptedError("Simulation stop requested")
        if not np.isfinite(case["audio"]).all():
            raise FloatingPointError(f"Nonfinite fixture: {case['id']}")
        if any(not LOW <= n["midi_pitch"] < LOW + PITCHES for n in case["notes"]):
            case["flags"].append("native_range_exceeded")
        for kind in range(3):
            ref = reference(case, kind)
            self_score = score_notes(ref, ref, 0.01, True)
            if ref and self_score["f1"] != 1:
                raise AssertionError(f"Reference self-match failed: {case['id']}")
        x = factorial_features(case["audio"], True)
        if x.shape != (3, 253, FRAMES) or not np.isfinite(x).all():
            raise AssertionError(f"Invalid feature fixture: {case['id']}")
        features.append(x)
        scored = oracle_case(case)
        add_scores(oracle_groups, case["group"], scored)
        if scored["status"] == "scored":
            for kind_name in KINDS:
                if scored.get(kind_name) and scored[kind_name]["50"]["onset"]["f1"] not in (
                    1.0,
                    None,
                ):
                    oracle_failures.append(
                        {
                            "case": case["id"],
                            "kind": kind_name,
                            "score": scored[kind_name]["50"]["onset"],
                        }
                    )
        entry = {k: v for k, v in case.items() if k not in ("audio", "curve_midi", "curve_active")}
        entry["audio_sha256"] = hashlib.sha256(case["audio"].tobytes()).hexdigest()
        if "curve_midi" in case:
            entry["curve_midi"] = case["curve_midi"].tolist()
            entry["curve_active"] = case["curve_active"].tolist()
        metadata.append(entry)
    pairs = [
        (a, b)
        for a, b in zip(cases, cases[1:], strict=False)
        if a["group"] == b["group"] == "ambiguity" and a["id"].endswith("-a")
    ]
    ambiguity = []
    for a, b in pairs:
        assert np.array_equal(a["audio"], b["audio"])
        assert a["notes"] != b["notes"]
        ambiguity.append(
            {"a": a["id"], "b": b["id"], "identical_audio": True, "different_ground_truth": True}
        )
    write_json(
        RUN / "manifest.json",
        {
            "created_at": timestamp(),
            "fingerprint": fingerprint,
            "case_count": len(cases),
            "groups": dict(Counter(c["group"] for c in cases)),
            "capability_flags": dict(Counter(flag for c in cases for flag in c["flags"])),
            "split": "P2 bank and analytic fixtures; development stress suite, not final test",
            "source_license": "Guitar-TECHS CC-BY-4.0; https://zenodo.org/records/14963133",
            "listening_reviewed": False,
            "model_promotion": False,
        },
    )
    write_json(RUN / "cases.json", metadata)
    write_json(
        RUN / "oracle.json",
        {
            "groups": counts_report(oracle_groups),
            "failures": oracle_failures,
            "ambiguity_pairs": ambiguity,
            "feature_contract": feature_contract(),
        },
    )
    return cases, features, hardware_fixtures(), fingerprint


def load_model(path: Path) -> tuple[PitchNetwork, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    weight = checkpoint["model"]["encoder.0.weight"]
    model = PitchNetwork(int(weight.shape[0]), input_channels=int(weight.shape[1])).to("mps")
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint["report"]


def evaluate_checkpoint(
    path: Path, cases: list[Case], inputs: list[np.ndarray], hardware: list[Case], fingerprint: str
) -> None:
    key = path.stem
    snapshot = RUN / "snapshots" / path.name
    output = RUN / "models" / f"{key}.json"
    sha256 = file_hash(path)
    if output.exists() and json.loads(output.read_text()).get("model_sha256") == sha256:
        return
    shutil.copyfile(path, snapshot)
    sha256 = file_hash(snapshot)
    model, report = load_model(snapshot)
    level = report["arm"]["level_channel"]
    groups: dict = {}
    curve_results = []
    worst = []
    detail_path = RUN / "models" / f"{key}.jsonl"
    temporary = detail_path.with_suffix(".tmp")
    with temporary.open("w") as stream, torch.no_grad():
        for start in range(0, len(cases), 8):
            if STOP.is_set() or (RUN / "STOP").exists():
                raise InterruptedError("Simulation stop requested")
            x = np.stack([input_for_arm(v, level) for v in inputs[start : start + 8]])
            probabilities = model(torch.from_numpy(x).to("mps")).sigmoid().cpu().numpy()
            if not np.isfinite(probabilities).all():
                raise FloatingPointError(f"Nonfinite model output: {key}")
            for offset, probability in enumerate(probabilities):
                case = cases[start + offset]
                estimated = predictions(probability)
                scored = score_case(case, estimated)
                add_scores(groups, case["group"], scored)
                row = {"case": case["id"], "group": case["group"], "scores": scored}
                if "curve_midi" in case:
                    proxy = curve_proxy(case, probability)
                    row["curve_proxy"] = proxy
                    curve_results.append({"case": case["id"], **proxy})
                if scored["status"] == "scored" and scored["performed"]:
                    score = scored["performed"]["50"]["onset"]
                    if score["reference_notes"] and score["f1"] is not None:
                        worst.append(
                            {"case": case["id"], "group": case["group"], "f1": score["f1"]}
                        )
                stream.write(json.dumps(row) + "\n")
            write_json(
                RUN / "status.json",
                {
                    "status": "evaluating",
                    "updated_at": timestamp(),
                    "pid": os.getpid(),
                    "model": key,
                    "model_trial": report["trial"],
                    "arm": report["arm"]["name"],
                    "case_done": min(start + 8, len(cases)),
                    "case_total": len(cases),
                    "llm_calls": 0,
                    "external_api_calls": 0,
                },
            )
    temporary.replace(detail_path)
    write_json(
        output,
        {
            "completed_at": timestamp(),
            "benchmark_fingerprint": fingerprint,
            "model_sha256": sha256,
            "model_trial": report["trial"],
            "seed": report["seed"],
            "arm": report["arm"],
            "case_count": len(cases),
            "groups": counts_report(groups),
            "continuous_pitch": curve_results,
            "hardware_open_strings": hardware_check(model, hardware, level),
            "worst_cases": sorted(worst, key=lambda r: r["f1"])[:30],
            "limits": "Synthetic stress cases; no listening review or original-song accuracy",
        },
    )
    del model
    torch.mps.empty_cache()


def write_midi(path: Path, notes: Notes) -> bool:
    if any(abs(n["midi_pitch"] - round(n["midi_pitch"])) > 1e-6 for n in notes):
        return False
    midi = mido.MidiFile(ticks_per_beat=480)
    conductor = mido.MidiTrack()
    conductor.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    midi.tracks.append(conductor)
    events: dict[str, list[tuple[int, int, Any]]] = {k: [] for k in KINDS}
    availability: dict[tuple[int, int], float] = {}
    channels = [k for k in range(16) if k != 9]
    for n in sorted(notes, key=lambda row: row["start_seconds"]):
        pitch = round(n["midi_pitch"])
        channel = next(c for c in channels if availability.get((c, pitch), 0) <= n["start_seconds"])
        availability[(channel, pitch)] = n["end_seconds"]
        start, end = round(n["start_seconds"] * 960), round(n["end_seconds"] * 960)
        for tick, order, message_type in (
            (start, 1, "note_on"),
            (max(end, start + 1), 0, "note_off"),
        ):
            events[n["kind"]].append(
                (
                    tick,
                    order,
                    mido.Message(
                        message_type, channel=channel, note=pitch, velocity=80 if order else 0
                    ),
                )
            )
    for kind in KINDS:
        track = mido.MidiTrack()
        track.append(mido.MetaMessage("track_name", name=kind, time=0))
        previous = 0
        for tick, _, message in sorted(events[kind], key=lambda row: (row[0], row[1])):
            track.append(message.copy(time=tick - previous))
            previous = tick
        midi.tracks.append(track)
    midi.save(str(path))
    return True


def guide_audio(notes: Notes) -> np.ndarray:
    events = [{**n, "position": None, "gain": 0.2, "curve": None, "harmonics": None} for n in notes]
    audio = render(events, {})
    return audio * min(1.0, 0.8 / max(float(np.max(np.abs(audio))), 1e-8))


def inference(model: PitchNetwork, audio: np.ndarray, level: bool) -> np.ndarray:
    x = factorial_features(audio, level)
    with torch.no_grad():
        return model(torch.from_numpy(x[None]).to("mps")).sigmoid().cpu().numpy()[0]


def streaming_probe(model: PitchNetwork, level: bool) -> dict[str, Any]:
    notes = [
        event(start, duration, pitch)
        for start, duration, pitch in (
            (0.0, 0.5, 52),
            (15.95, 0.7, 52),
            (16.05, 0.5, 64),
            (31.95, 0.7, 59),
            (32.05, 0.5, 67),
            (39.0, 0.6, 64),
        )
    ]
    audio = render(notes, {}, duration=40) * 0.5
    whole = decode(inference(model, audio, level), 0)
    chunked = []
    for start in (0, 16, 32):
        left, right = max(0, start - 0.3), min(40, start + 16.3)
        probability = inference(model, audio[round(left * SR) : round(right * SR)], level)
        for n in decode(probability, 0):
            onset = n["start_seconds"] + left
            if start <= onset < min(start + 16, 40):
                chunked.append(
                    {**n, "start_seconds": onset, "end_seconds": min(n["end_seconds"] + left, 40.0)}
                )
    whole = [
        {**n, "end_seconds": min(n["end_seconds"], 40.0)} for n in whole if n["start_seconds"] < 40
    ]
    return {
        "duration_seconds": 40,
        "whole_vs_chunked_onset_agreement": score_notes(whole, chunked, 0.05, False),
        "whole_reference": score_notes(notes, whole, 0.05, False),
        "chunked_reference": score_notes(notes, chunked, 0.05, False),
        "whole_with_offset": score_notes(notes, whole, 0.05, True),
        "chunked_with_offset": score_notes(notes, chunked, 0.05, True),
        "limits": "Controlled long analytic signal; agreement does not prove correct notes",
    }


def export_review(cases: list[Case], inputs: list[np.ndarray]) -> None:
    directory = RUN / "review"
    marker = directory / "manifest.json"
    if (
        marker.exists()
        and (RUN / "integration-probes.json").exists()
        and (RUN / "review-package.zip").exists()
    ):
        return
    path = RUN / "models/primary-01.jsonl"
    if not path.exists():
        return
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    selected: dict[str, tuple[float, str]] = {}
    for row in rows:
        scored = row["scores"]
        if scored["status"] != "scored" or not scored.get("performed"):
            continue
        score = scored["performed"]["50"]["onset"]
        if score["reference_notes"] and score["f1"] is not None:
            key = row["group"]
            if key not in selected or score["f1"] < selected[key][0]:
                selected[key] = (score["f1"], row["case"])
    model, report = load_model(RUN / "snapshots/primary-01.pt")
    directory.mkdir(exist_ok=True)
    exports = []
    with torch.no_grad():
        for _, case_id in list(selected.values())[:16]:
            index = next(i for i, case in enumerate(cases) if case["id"] == case_id)
            case = cases[index]
            x = input_for_arm(inputs[index], report["arm"]["level_channel"])
            probability = model(torch.from_numpy(x[None]).to("mps")).sigmoid().cpu().numpy()[0]
            estimated = [n for group in predictions(probability) for n in group]
            reference_notes = [n for kind in range(3) for n in reference(case, kind)]
            folder = directory / case_id
            folder.mkdir(exist_ok=True)
            sf.write(folder / "input.wav", case["audio"], SR, subtype="FLOAT")
            sf.write(
                folder / "reference-guide.wav", guide_audio(reference_notes), SR, subtype="PCM_16"
            )
            sf.write(folder / "prediction-guide.wav", guide_audio(estimated), SR, subtype="PCM_16")
            reference_midi = write_midi(folder / "reference.mid", reference_notes)
            write_midi(folder / "prediction.mid", estimated)
            write_json(
                folder / "notes.json",
                {
                    "reference": reference_notes,
                    "prediction": estimated,
                    "params": case["params"],
                    "flags": case["flags"],
                    "reference_midi_written": reference_midi,
                },
            )
            exports.append({"case": case_id, "group": case["group"]})
    write_json(
        marker,
        {
            "model": "primary-01",
            "cases": exports,
            "purpose": "Reproducible failures, not approved transcriptions",
            "guides": "Neutral synthetic pitch/timing guides; not matching effect timbre",
            "listening_reviewed": False,
        },
    )
    shutil.make_archive(str(RUN / "review-package"), "zip", directory)
    stereo = [c for c in cases if c["group"] == "stereo"]
    original = inference(model, stereo[0]["audio"], False)
    invariance = {
        c["id"]: float(np.max(np.abs(inference(model, c["audio"], False) - original)))
        for c in stereo[1:]
    }
    write_json(
        RUN / "integration-probes.json",
        {
            "model": "primary-01",
            "stereo_probability_max_absolute_difference": invariance,
            "streaming": streaming_probe(model, False),
        },
    )
    del model
    torch.mps.empty_cache()


def summarize() -> None:
    reports = [json.loads(p.read_text()) for p in sorted((RUN / "models").glob("primary-*.json"))]
    arms: dict[str, Any] = {}
    for report in reports:
        arms.setdefault(report["arm"]["name"], []).append(report)
    summary: dict[str, Any] = {
        "updated_at": timestamp(),
        "primary_models_completed": len(reports),
        "arms": {},
    }
    for arm, rows in arms.items():
        groups: dict[str, Any] = {}
        for group in rows[0]["groups"]:
            groups[group] = {}
            for kind in KINDS:
                for variant in ("onset", "onset_offset"):
                    metric = f"{kind}:50:{variant}"
                    metrics = [r["groups"][group].get(metric) for r in rows]
                    values = [m["f1"] for m in metrics if m and m["f1"] is not None]
                    if values:
                        groups[group][metric] = {
                            "mean_f1": float(np.mean(values)),
                            "n": len(values),
                            "standard_deviation": float(np.std(values, ddof=1))
                            if len(values) > 1
                            else None,
                        }
            if group == "noise":
                values = [
                    sum(r["groups"][group][f"{k}:50:onset"]["fp"] for k in KINDS) for r in rows
                ]
                groups[group]["false_notes"] = {"mean": float(np.mean(values)), "n": len(values)}
        summary["arms"][arm] = {"models": len(rows), "groups": groups}
    summary["readiness"] = (
        "Not automatically approved for human review; inspect failures and unsupported capabilities"
    )
    summary["listening_reviewed"] = False
    write_json(RUN / "summary.json", summary)


def request_stop(signum: int, frame: Any) -> None:
    STOP.set()


def main(watch: bool = False) -> None:
    for directory in (RUN, RUN / "models", RUN / "snapshots"):
        directory.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("pre_review")
    logger.setLevel(logging.INFO)
    handler = RotatingFileHandler(RUN / "worker.log", maxBytes=5_000_000, backupCount=2)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    torch.set_num_threads(2)
    with (RUN / "worker.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if (RUN / "STOP").exists():
                return
            write_json(
                RUN / "status.json",
                {
                    "status": "preparing",
                    "updated_at": timestamp(),
                    "pid": os.getpid(),
                    "llm_calls": 0,
                    "external_api_calls": 0,
                },
            )
            cases, inputs, hardware, fingerprint = prepare()
            while True:
                paths = [
                    *sorted((ROOT / "models/continuous").glob("primary-*.pt")),
                    *sorted((ROOT / "models/continuous").glob("latest-*.pt")),
                ]
                for path in paths:
                    if STOP.is_set() or (RUN / "STOP").exists():
                        raise InterruptedError("Simulation stop requested")
                    logger.info("Inspecting model %s", path.name)
                    evaluate_checkpoint(path, cases, inputs, hardware, fingerprint)
                    summarize()
                export_review(cases, inputs)
                write_json(
                    RUN / "status.json",
                    {
                        "status": "waiting_for_models" if watch else "complete",
                        "updated_at": timestamp(),
                        "pid": os.getpid(),
                        "primary_models_completed": len(
                            list((RUN / "models").glob("primary-*.json"))
                        ),
                        "case_total": len(cases),
                        "llm_calls": 0,
                        "external_api_calls": 0,
                    },
                )
                if not watch:
                    return
                STOP.wait(60)
        except InterruptedError:
            write_json(RUN / "status.json", {"status": "stopped", "updated_at": timestamp()})
        except Exception:
            logger.exception("Simulation worker failed")
            write_json(
                RUN / "status.json",
                {"status": "error", "updated_at": timestamp(), "pid": os.getpid()},
            )
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run controlled pre-review guitar simulations locally"
    )
    parser.add_argument(
        "--watch", action="store_true", help="Evaluate newly completed local models"
    )
    main(parser.parse_args().watch)
