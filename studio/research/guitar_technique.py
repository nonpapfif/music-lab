"""Evaluate conservative guitar technique marks against human-labeled recordings."""

import argparse
import itertools
import json
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast
from xml.etree import ElementTree as ET

import mido
import numpy as np
from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import expit

from acoustic.features import RATE
from acoustic.file_identity import file_sha256
from acoustic.guitar_technique_features import FEATURES, candidates
from acoustic.note_model import BasicPitch
from acoustic.transcription_media import decode
from research.guitar_technique_features import physical_scores

Record = dict[str, Any]
KINDS = ("bend", "slide", "vibrato", "palm_mute", "hammer_on", "pull_off", "dead_note")


def idmt_labels(path: Path) -> list[Record]:
    labels = []
    for event in ET.parse(path).getroot().findall(".//event"):
        pitch = int(event.findtext("pitch", "0"))
        start = float(event.findtext("onsetSec", "nan"))
        end = float(event.findtext("offsetSec", "nan"))
        expression = event.findtext("expressionStyle", "")
        excitation = event.findtext("excitationStyle", "")
        mark = {"BE": "bend", "SL": "slide", "VI": "vibrato", "DN": "dead_note"}.get(expression)
        kinds = [mark] if mark else []
        if excitation == "MU" and expression != "DN":
            kinds.append("palm_mute")
        if end > start >= 0:
            labels.append({"pitch": pitch, "start": start, "end": end, "kinds": kinds})
    return labels


def techs_labels(path: Path, kind: str) -> list[Record]:
    """Category-labeled exercises with pickup MIDI timestamps (not hand-aligned)."""
    active: dict[tuple[int, int], list[float]] = defaultdict(list)
    labels = []
    clock = 0.0
    for msg in mido.MidiFile(path):
        clock += msg.time
        if msg.type not in ("note_on", "note_off"):
            continue
        key = msg.channel, msg.note
        if msg.type == "note_on" and msg.velocity:
            active[key].append(clock)
        elif active[key]:
            start = active[key].pop(0)
            if clock - start >= 0.055 and 40 <= msg.note <= 88:
                labels.append(
                    {
                        "pitch": msg.note,
                        "start": start,
                        "end": clock,
                        "kinds": [kind] if kind else [],
                    }
                )
    return labels


def pairs(
    ref: list[Record], est: list[Record], tolerance: float = 0.05, interval: bool = False
) -> list[tuple[int, int]]:
    """Maximum cardinality then minimum onset error, integer note pitch exact."""
    result: list[tuple[int, int]] = []
    for pitch in {n["pitch"] for n in ref} & {n["pitch"] for n in est}:
        r = [(i, n) for i, n in enumerate(ref) if n["pitch"] == pitch]
        e = [(j, n) for j, n in enumerate(est) if n["pitch"] == pitch]
        errors = abs(np.array([n["start"] for _, n in r])[:, None] - [n["start"] for _, n in e])
        valid = errors <= tolerance
        if interval:
            end_errors = abs(np.array([n["end"] for _, n in r])[:, None] - [n["end"] for _, n in e])
            valid &= (
                end_errors
                <= np.maximum(0.05, [0.2 * (n["end"] - n["start"]) for _, n in r])[:, None]
            )
        a, b = linear_sum_assignment(np.where(valid, errors, min(len(r), len(e)) + 1))
        result.extend((r[i][0], e[j][0]) for i, j in zip(a, b) if valid[i, j])
    return result


def extract_item(
    model: BasicPitch, audio: Path, labels: list[Record], name: str, label: Path | None
) -> Record:
    x = decode(audio)
    notes = model.predict(x, family="guitar")
    items = candidates(x, notes)
    return {
        "id": name,
        "audio": str(audio),
        "audio_sha256": file_sha256(audio),
        "label": str(label) if label else None,
        "label_sha256": file_sha256(label) if label else None,
        "seconds": len(x) / RATE,
        "reference": labels,
        "raw_notes": [asdict(n) for n in notes],
        "candidates": [
            {"note": asdict(c.note), "features": c.features, "physical": physical_scores(c)}
            for c in items
        ],
    }


def extract_idmt(data: Path, output: Path, group: str, prefix: str = "") -> None:
    model = BasicPitch()
    output.mkdir(parents=True, exist_ok=True)
    for label in sorted(data.glob(f"annotation/{group}*.xml")):
        audio = data / "audio" / f"{label.stem}.wav"
        if not audio.is_file():
            continue
        name = prefix + label.stem
        result = output / f"{name}.json"
        if not result.exists():
            item = extract_item(model, audio, idmt_labels(label), name, label)
            result.write_text(json.dumps(item, allow_nan=False) + "\n")
            print(label.stem, len(item["reference"]), len(item["candidates"]), flush=True)


def extract_techs(data: Path, output: Path, capture: str) -> None:
    model = BasicPitch()
    output.mkdir(parents=True, exist_ok=True)
    for category, kind in (
        ("Bendings", "bend"),
        ("Vibrato", "vibrato"),
        ("PalmMute", "palm_mute"),
        ("Harmonics", ""),
        ("PinchHarmonics", ""),
    ):
        audio = data / "audio" / capture / f"{capture}_{category}.wav"
        label = data / "midi" / f"midi_{category}.mid"
        if not audio.is_file() or not label.is_file():
            continue
        result = output / f"{category}.json"
        if not result.exists():
            item = extract_item(model, audio, techs_labels(label, kind), category, label)
            result.write_text(json.dumps(item, allow_nan=False) + "\n")
            print(category, len(item["reference"]), len(item["candidates"]), flush=True)


def extract_clips(data: Path, output: Path, dataset: str) -> None:
    """Class-labeled audio; no invented note timestamps."""
    model = BasicPitch()
    output.mkdir(parents=True, exist_ok=True)
    mapping = {
        "0": "normal",
        "1": "legato",
        "2": "tap",
        "3": "sweep",
        "4": "vibrato",
        "5": "hammer_on",
        "6": "pull_off",
        "7": "slide",
        "8": "bend",
    }
    egipt = {"ordinario": "normal", "hammer-on": "hammer_on", "pull-off": "pull_off"}
    for audio in sorted(data.rglob("*.wav")):
        if dataset == "guitar-style":
            category = mapping[audio.stem.split("_")[1]]
        else:
            category = egipt.get(audio.parent.name, audio.parent.name)
        result = output / f"{audio.stem}.json"
        if not result.exists():
            item = extract_item(model, audio, [], audio.stem, None)
            item["category"] = category
            result.write_text(json.dumps(item, allow_nan=False) + "\n")
            print(category, audio.stem, len(item["candidates"]), flush=True)


def samples(items: list[Record], kind: str, tolerance: float) -> tuple[np.ndarray, np.ndarray]:
    x, y = [], []
    for item in items:
        candidates_ = item["candidates"]
        assignment = {
            j: set(item["reference"][i]["kinds"])
            for i, j in pairs(item["reference"], [c["note"] for c in candidates_], tolerance)
        }
        for j, c in enumerate(candidates_):
            x.append(c["features"])
            y.append(float(kind in assignment.get(j, set())))
    return np.array(x), np.array(y)


def logistic_fit(items: list[Record], kind: str, tolerance: float, regularization: float) -> Record:
    x, y = samples(items, kind, tolerance)
    # Robust feature scaling and small L2-regularized, class-balanced logistic ranker.
    location = np.median(x, axis=0)
    scale = np.maximum(np.std(x, axis=0), 1e-3)
    z = np.clip((x - location) / scale, -6, 6)
    z = np.column_stack((np.ones(len(z)), z))
    weight = np.where(y > 0, 0.5 / max(1, np.sum(y)), 0.5 / max(1, np.sum(1 - y)))

    def loss(w: np.ndarray) -> tuple[float, np.ndarray]:
        logits = z @ w
        penalty = np.r_[0.0, w[1:]]
        value = np.sum(weight * (np.logaddexp(0, logits) - y * logits)) + regularization * np.sum(
            penalty**2
        )
        grad = z.T @ (weight * (expit(logits) - y)) + 2 * regularization * penalty
        return float(value), grad

    opt = minimize(loss, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B")
    return {
        "feature_names": FEATURES,
        "location": location.tolist(),
        "scale": scale.tolist(),
        "weights": opt.x.tolist(),
    }


def rank(row: Record, kind: str, policy: Record) -> float:
    if policy["method"] == "physical":
        return float(row["physical"][kind])
    if policy["method"] == "vibrato_shape":
        f = dict(zip(FEATURES, row["features"]))
        if (
            abs(f["initial"]) <= 0.4
            and f["periodicity"] >= 0.9
            and f["continuity"] >= 0.65
            and f["vibrato_fit"] >= 0.75
            and f["vibrato_cycles"] >= 1.7
            and f["range"] <= 0.9
        ):
            return float(f["vibrato_amplitude"])
        return 0.0
    z = np.clip((np.array(row["features"]) - policy["location"]) / policy["scale"], -6, 6)
    w = policy["weights"]
    return float(expit(w[0] + np.dot(z, w[1:])))


def predictions(item: Record, policies: dict[str, Record]) -> list[Record]:
    marks = []
    for row in item["candidates"]:
        kinds = [
            kind
            for kind, p in policies.items()
            if p["threshold"] is not None and rank(row, kind, p) >= p["threshold"]
        ]
        if kinds:
            marks.append({**row["note"], "kinds": kinds})
    return marks


def count(
    item: Record, estimated: list[Record], kind: str, tolerance: float, interval: bool = False
) -> Record:
    ref = [r for r in item["reference"] if kind in r["kinds"]]
    est = [e for e in estimated if kind in e["kinds"]]
    tp = len(pairs(ref, est, tolerance, interval))
    return {"tp": tp, "fp": len(est) - tp, "fn": len(ref) - tp, "seconds": item["seconds"]}


def summarize(counts: list[Record]) -> Record:
    tp, fp, fn = (sum(c[k] for c in counts) for k in ("tp", "fp", "fn"))
    seconds = sum(c["seconds"] for c in counts)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "fp_per_min": fp / max(seconds / 60, 1e-9),
    }


def select(items: list[Record], kind: str, policy: Record, tolerance: float) -> Record:
    scores = [[rank(row, kind, policy) for row in i["candidates"]] for i in items]
    values = sorted({score for item in scores for score in item if score > 0})
    baseline = summarize([count(i, [], kind, tolerance) for i in items])
    if not values:
        return {**policy, "threshold": None, "tuning": baseline}
    thresholds = sorted(
        {float(q) for q in np.quantile(values, np.linspace(0, 1, 201))} | {max(values) + 1e-6}
    )
    best: Record = {**policy, "threshold": None, "tuning": baseline}
    for threshold in thresholds:
        counts = []
        for item, item_scores in zip(items, scores):
            marks = [
                {**row["note"], "kinds": [kind]}
                for row, score in zip(item["candidates"], item_scores)
                if score >= threshold
            ]
            counts.append(count(item, marks, kind, tolerance))
        metric = summarize(counts)
        if (
            metric["precision"] >= 0.9
            and metric["fp_per_min"] <= 2
            and metric["f1"] > best["tuning"]["f1"]
        ):
            best = {**policy, "threshold": threshold, "tuning": metric}
    return best


def load(folder: Path) -> list[Record]:
    return [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]


def gate_grid(cohorts: list[tuple[list[Record], float]], kind: str) -> list[Record]:
    """Search tuning-only physical gates; maximize worst cohort F1 then total F1."""
    inputs = []
    for items, tolerance in cohorts:
        x, y = samples(items, kind, tolerance)
        f = {name: x[:, j] for j, name in enumerate(FEATURES)}
        seconds = sum(item["seconds"] for item in items)
        n = sum(kind in r["kinds"] for item in items for r in item["reference"])
        inputs.append((f, y.astype(bool), seconds, n))
    names: tuple[str, ...]
    grid: Iterable[tuple[float, ...]]
    if kind == "vibrato":
        names = ("anchor", "periodicity", "continuity", "fit", "cycles", "amplitude", "range")
        grid = itertools.product(
            [0.3, 0.4],
            [0.9, 0.95, 0.97],
            [0.65, 0.8, 0.9],
            [0.65, 0.75, 0.8, 0.85, 0.9],
            [1.7, 1.85, 2.0, 2.2, 2.4, 2.6],
            [0.025, 0.035, 0.045, 0.055, 0.07, 0.09],
            [0.6, 0.75, 0.9],
        )
    else:
        names = (
            "periodicity",
            "range",
            "min_continuity",
            "max_continuity",
            "decay_80",
            "decay_160",
            "crest",
            "preceding_energy",
        )
        grid = itertools.product(
            [0.9, 0.95, 0.97],
            [0.25, 0.4, 0.5],
            [0.3, 0.4, 0.5, 0.65],
            [0.85, 0.95, 1],
            [4, 5, 6, 8, 10, 15],
            [8, 10, 15, 20, 25],
            [8, 10, 13, 16],
            [-5, -10, -20, -30],
        )
    results = []
    for params in cast(Iterable[tuple[float, ...]], grid):
        scores = []
        for f, y, seconds, n in inputs:
            if kind == "vibrato":
                anchor, q, c, fit, cycles, amplitude, extent = params
                pred = (
                    (abs(f["initial"]) <= anchor)
                    & (f["periodicity"] >= q)
                    & (f["continuity"] >= c)
                    & (f["vibrato_fit"] >= fit)
                    & (f["vibrato_cycles"] >= cycles)
                    & (f["vibrato_amplitude"] >= amplitude)
                    & (f["range"] <= extent)
                )
            else:
                q, extent, low, high, d1, d2, crest, pre = params
                pred = (
                    (abs(f["initial"]) <= 0.35)
                    & (f["periodicity"] >= q)
                    & (f["range"] <= extent)
                    & (f["continuity"] >= low)
                    & (f["continuity"] <= high)
                    & (f["decay_80"] >= d1)
                    & (f["decay_160"] >= d2)
                    & (f["crest"] >= crest)
                    & (f["preceding_energy"] <= pre)
                )
            tp, fp = int(np.sum(pred & y)), int(np.sum(pred & ~y))
            metric = summarize([{"tp": tp, "fp": fp, "fn": n - tp, "seconds": seconds}])
            if metric["precision"] < 0.9 or metric["fp_per_min"] > 2:
                break
            scores.append(metric)
        else:
            results.append(
                {
                    "parameters": dict(zip(names, params)),
                    "cohorts": scores,
                    "min_f1": min(s["f1"] for s in scores),
                    "sum_f1": sum(s["f1"] for s in scores),
                }
            )
    return sorted(
        results,
        key=lambda r: (r["min_f1"], r["sum_f1"], tuple(r["parameters"].values())),
        reverse=True,
    )[:20]


def tune(ar: Path, techs_di: Path, techs_amp: Path, output: Path) -> None:
    all_ar = load(ar)
    calibration = [
        i
        for i in all_ar
        if re.search(r"_Lick(?:1|4|6|9)_", i["id"]) or "vibrato" in i["id"] or "_DN_" in i["id"]
    ]
    train = [i for i in all_ar if i not in calibration]
    alternatives: Record = {}
    for kind in KINDS:
        policies: list[Record] = [{"method": "physical"}]
        if kind == "vibrato":
            policies.append({"method": "vibrato_shape"})
        _, y = samples(train, kind, 0.05)
        if np.sum(y) >= 5:
            policies += [
                {"method": "logistic", "regularization": r, **logistic_fit(train, kind, 0.05, r)}
                for r in (0.005, 0.03, 0.12)
            ]
        alternatives[kind] = []
        for p in policies:
            policy = select(calibration, kind, p, 0.05)
            policy["all_ar"] = summarize(
                [count(i, predictions(i, {kind: policy}), kind, 0.05) for i in all_ar]
            )
            alternatives[kind].append(policy)
    cohorts = [(all_ar, 0.05), (load(techs_di), 0.10), (load(techs_amp), 0.10)]
    gates = {kind: gate_grid(cohorts, kind) for kind in ("vibrato", "palm_mute")}
    output.write_text(json.dumps({"alternatives": alternatives, "gates": gates}, indent=2))


def clip_scores(items: list[Record], output: Path, policies: Path | None = None) -> None:
    """Exploratory class presence only; a clip label is not a note-interval label."""
    rows: Record = {}
    selected: Record = {} if policies is None else json.loads(policies.read_text())["selected"]
    for kind in ("bend", "slide", "hammer_on", "pull_off", "vibrato"):
        x = np.array(
            [max((r["physical"][kind] for r in i["candidates"]), default=0.0) for i in items]
        )
        y = np.array([i["category"] == kind for i in items])
        if policies is None:
            best: tuple[float, float | None] = (0.0, None)
            for threshold in sorted(set(x[x > 0])):
                marked = x >= threshold
                tp = int(np.sum(marked & y))
                fp = int(np.sum(marked & ~y))
                metric = summarize(
                    [
                        {
                            "tp": tp,
                            "fp": fp,
                            "fn": int(np.sum(y)) - tp,
                            "seconds": 60,
                        }
                    ]
                )
                if metric["precision"] >= 0.9 and metric["f1"] > best[0]:
                    best = (metric["f1"], float(threshold))
            selected[kind] = best[1]
        threshold = selected[kind]
        marked = x >= threshold if threshold is not None else np.zeros(len(x), dtype=bool)
        tp = int(np.sum(marked & y))
        fp = int(np.sum(marked & ~y))
        fn = int(np.sum(y)) - tp
        rows[kind] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": tp / max(1, tp + fp),
            "recall": tp / max(1, tp + fn),
            "f1": 2 * tp / max(1, 2 * tp + fp + fn),
            "items": [
                {
                    "id": i["id"],
                    "category": i["category"],
                    "score": float(score),
                    "marked": bool(mark),
                }
                for i, score, mark in zip(items, x, marked)
            ],
        }
    output.write_text(json.dumps({"selected": selected, "metrics": rows}, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    i = sub.add_parser("idmt")
    i.add_argument("data", type=Path)
    i.add_argument("output", type=Path)
    i.add_argument("--group", required=True)
    i.add_argument("--prefix", default="")
    t = sub.add_parser("techs")
    t.add_argument("data", type=Path)
    t.add_argument("output", type=Path)
    t.add_argument("--capture", required=True)
    c = sub.add_parser("clips")
    c.add_argument("data", type=Path)
    c.add_argument("output", type=Path)
    c.add_argument("--dataset", choices=("egipt", "guitar-style"), required=True)
    e = sub.add_parser("clip-scores")
    e.add_argument("features", type=Path)
    e.add_argument("output", type=Path)
    e.add_argument("--policies", type=Path)
    g = sub.add_parser("tune")
    g.add_argument("idmt", type=Path)
    g.add_argument("techs_di", type=Path)
    g.add_argument("techs_amp", type=Path)
    g.add_argument("output", type=Path)
    args = p.parse_args()
    if args.command == "idmt":
        extract_idmt(args.data, args.output, args.group, args.prefix)
    elif args.command == "techs":
        extract_techs(args.data, args.output, args.capture)
    elif args.command == "clips":
        extract_clips(args.data, args.output, args.dataset)
    elif args.command == "clip-scores":
        clip_scores(load(args.features), args.output, args.policies)
    else:
        tune(args.idmt, args.techs_di, args.techs_amp, args.output)


if __name__ == "__main__":
    main()
