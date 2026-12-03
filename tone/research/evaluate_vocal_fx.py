"""Calibrate on singer-disjoint renders, then score frozen Mantra estimates."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from vocal_fx import (
    EFFECTS,
    HARMONY_CLASSES,
    RATE,
    SCHEMA,
    calibrated_estimates,
    features,
    harmony_class_name,
    joint_harmony_choice,
    read_audio,
    signal_estimates,
)

PARAMETERS = (
    "reverb_decay", "reverb_rt60", "reverb_pre_ms", "reverb_mix",
    "delay_ms", "delay_feedback", "delay_mix", "delay_ping",
    "doubler_spread", "doubler_db", "chorus_depth", "chorus_mix", "chorus_width",
    "harmony_scale", "harmony_abs", "harmony_above", "tune_strength",
    "sat_gain", "sat_drive_db", "comp_amount", "comp_ratio", "eq_tilt_db",
)
BINARY = set(EFFECTS) | {
    "delay_ping", "harmony_scale", "harmony_above", "delay_peak_valid", "delay_whiten_valid",
    "harmony_mode_interval_joint",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def extract_row(args: tuple[Path, Path, Path], active: bool = False) -> str:
    root, label, audio = args
    path = root / f"features-v{SCHEMA}" / label.relative_to(root / "renders")
    if audio != label.with_suffix(".wav"):
        path = root / f"separated-features-v{SCHEMA}" / label.relative_to(root / "renders")
    if active:
        if audio != label.with_suffix(".wav"):
            raise ValueError("Active-view extraction uses the unseparated render")
        path = root / f"active-features-v{SCHEMA}" / label.relative_to(root / "renders")
    record = json.loads(label.read_text())
    if record.get("mismatch"):
        raise ValueError(f"AU parameter readback mismatch: {label}")
    if path.exists():
        previous = json.loads(path.read_text())
        if (previous["audio_sha256"] != sha(audio)
                or previous["source_sha256"] != record["source_sha256"]
                or previous["split"] != record["split"]
                or previous.get("label_sha256", sha(label)) != sha(label)):
            raise ValueError(f"Cached feature identity mismatch: {path}")
        return str(path)
    samples = read_audio(audio, 0, 30)
    if active:
        # Fixed crop independent of the FX label: do not grant the estimator known padding.
        # Rendered input includes 3.5 seconds of appended silence; omit that and 200 ms
        # before it, plus the first 400 ms of the singing excerpt.
        samples = samples[:, round(.4 * RATE):-round(3.7 * RATE)]
    feat = features(samples)
    truth = record["truth"]
    if "harmony_interval" in truth:
        truth["harmony_abs"] = abs(truth["harmony_interval"])
    if "delay_time_control" in truth:
        # Confirmed against AU labels at normalized values 0, .25, .5, .75 and 1.
        # Keep the independent impulse measurement (when available) separate.
        if "delay_ms" in truth:
            truth["delay_probe_ms"] = truth["delay_ms"]
        truth["delay_ms"] = 27 + 2973 * truth["delay_time_control"]**2.5
    if "delay_ms" in truth:
        truth["delay_peak_valid"] = float(abs(truth["delay_ms"] - feat["echo_ms"]) < 15)
        truth["delay_whiten_valid"] = float(abs(truth["delay_ms"] - feat["echo_whiten_ms"]) < 15)
    result = {**record, "truth": truth, "audio": str(audio), "audio_sha256": sha(audio),
              "label": str(label), "label_sha256": sha(label), "features": feat,
              "view": "active" if active else "full",
              "sample_id": f"{label}#active" if active else str(label)}
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, result)
    return str(path)


def extract_active_row(args: tuple[Path, Path, Path]) -> str:
    return extract_row(args, active=True)


def collect(root: Path, split: str, workers: int, active: bool = False) -> None:
    jobs = []
    for label in sorted((root / "renders").glob("*/*/[0-9][0-9].json")):
        record = json.loads(label.read_text())
        if record["split"] == split:
            if active and split == "tune":
                # Fixed first variant of each effect and the stacked chains.
                index = int(label.stem)
                first = set(range(1, 18 if record["engine"] == "au" else 16, 2))
                stacked = {19, 20, 21} if record["engine"] == "au" else {17, 18, 19}
                if index not in ({0} | first | stacked):
                    continue
            jobs.append((root, label, label.with_suffix(".wav")))
    if not jobs:
        raise ValueError(f"No renders for {split}")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        process = extract_active_row if active else extract_row
        for i, _ in enumerate(pool.map(process, jobs), 1):
            if i % 20 == 0 or i == len(jobs):
                print(split, i, "/", len(jobs), flush=True)


def rows(
    root: Path, split: str, separated: bool = False, active: bool = False,
) -> list[dict[str, Any]]:
    folder = (f"active-features-v{SCHEMA}" if active else
              f"separated-features-v{SCHEMA}" if separated else f"features-v{SCHEMA}")
    result = []
    for path in sorted((root / folder).glob("*/*/[0-9][0-9].json")):
        row = json.loads(path.read_text())
        if row["split"] == split:
            result.append(row)
    if not result:
        raise ValueError(f"No {split} features in {folder}")
    return result


def arrays(records: list[dict[str, Any]], target: str) -> tuple[np.ndarray, np.ndarray, list[int]]:
    indices = [i for i, row in enumerate(records) if target in row["truth"]]
    return (
        np.array([[records[i]["features"][f] for f in sorted(records[i]["features"])]
                  for i in indices]),
        np.array([records[i]["truth"][target] for i in indices]), indices,
    )


def fit(records: list[dict[str, Any]], target: str) -> Any:
    ensemble = importlib.import_module("sklearn.ensemble")
    x, y, _ = arrays(records, target)
    if not len(y):
        raise ValueError(f"No calibration labels: {target}")
    if target in BINARY:
        model = ensemble.ExtraTreesClassifier(
            n_estimators=64, max_depth=7, min_samples_leaf=2, max_features=.65,
            class_weight="balanced", random_state=73, n_jobs=1,
        )
    else:
        model = ensemble.ExtraTreesRegressor(
            n_estimators=64, max_depth=7, min_samples_leaf=2, max_features=.65,
            random_state=73, n_jobs=1,
        )
    model.fit(x, y)
    return model


def predict(model: Any, x: np.ndarray, target: str) -> np.ndarray:
    if target not in BINARY:
        return np.asarray(model.predict(x))
    classes = list(model.classes_)
    return (np.asarray(model.predict_proba(x)[:, classes.index(1)])
            if 1 in classes else np.zeros(len(x)))


def f1(y: np.ndarray, decision: np.ndarray) -> float:
    tp = int(np.sum((y == 1) & decision))
    fp = int(np.sum((y == 0) & decision))
    fn = int(np.sum((y == 1) & ~decision))
    return 2 * tp / max(1, 2 * tp + fp + fn)


def forest_json(model: Any, target: str) -> list[list[list[float]]]:
    exported = []
    for estimator in model.estimators_:
        tree = estimator.tree_
        values = tree.value[:, 0]
        if target in BINARY:
            classes = list(model.classes_)
            values = (values[:, classes.index(1)] / np.maximum(values.sum(axis=1), 1e-12)
                      if 1 in classes else np.zeros(len(values)))
        else:
            values = values[:, 0]
        exported.append([[int(tree.feature[i]), float(tree.threshold[i]),
                          int(tree.children_left[i]), int(tree.children_right[i]), float(values[i])]
                         for i in range(tree.node_count)])
    return exported


def knn(train: list[dict[str, Any]], target: str, x: np.ndarray) -> np.ndarray:
    """Independent robust-distance nearest-neighbour calibration comparator."""
    tx, ty, _ = arrays(train, target)
    center = np.median(tx, axis=0)
    scale = np.maximum(np.percentile(tx, 75, axis=0) - np.percentile(tx, 25, axis=0), 1e-6)
    t = np.clip((tx - center) / scale, -6, 6)
    v = np.clip((x - center) / scale, -6, 6)
    distances = ((t[None, :, :] - v[:, None, :])**2).mean(axis=2)
    neighbors = np.argsort(distances, axis=1)[:, :min(7, len(ty))]
    weights = 1 / np.maximum(np.take_along_axis(distances, neighbors, axis=1), .01)
    return np.asarray(np.sum(ty[neighbors] * weights, axis=1) / weights.sum(axis=1))


def calibrate_harmony(
    root: Path, original: list[dict[str, Any]], model: dict[str, Any],
) -> None:
    extra = rows(root / "harmony-challenge", "tune")
    if len(extra) != 96 or len({r["group"] for r in extra}) != 6:
        raise ValueError("Expected 96 independent phrase harmony tuning examples")
    records = [r for r in original if r["truth"]["harmony"]] + extra
    names = model["features"]
    keys = [f for f in names if f.startswith(("harm_", "interval_"))
            or f in ("harmony_frames", "pitch_motion_50", "pitch_motion_90")]
    columns = [names.index(f) for f in keys]
    groups = sorted({r["group"] for r in records})
    ensemble = importlib.import_module("sklearn.ensemble")

    def matrix(data: list[dict[str, Any]]) -> np.ndarray:
        return np.array([[r["features"][f] for f in keys] for r in data])

    def label(row: dict[str, Any]) -> int:
        t = row["truth"]
        return HARMONY_CLASSES.index((int(t["harmony_scale"]), int(t["harmony_interval"])))

    def fit_joint(data: list[dict[str, Any]]) -> Any:
        forest = ensemble.ExtraTreesClassifier(
            n_estimators=128, max_depth=6, min_samples_leaf=2, max_features=.8,
            class_weight="balanced", random_state=119, n_jobs=1,
        )
        forest.fit(matrix(data), np.array([label(r) for r in data]))
        return forest

    cv = []
    for i in range(4):
        held = set(groups[i::4])
        train = [r for r in records if r["group"] not in held]
        val = [r for r in records if r["group"] in held]
        forest = fit_joint(train)
        for row, prob in zip(val, forest.predict_proba(matrix(val)), strict=True):
            scores = dict.fromkeys((harmony_class_name(*c) for c in HARMONY_CLASSES), 0.)
            for cls, value in zip(forest.classes_, prob, strict=True):
                scores[harmony_class_name(*HARMONY_CLASSES[cls])] = float(value)
            cv.append({"group": row["group"], "label": row["label"], "features": row["features"],
                       "truth": label(row), "scores": scores})
    options = [("forest", .12, 1.)]
    options += [("direct", v, 1.) for v in (.05, .08, .12, .18, .25)]
    options += [("hybrid", v, c) for v in (.08, .12, .18) for c in (.75, .85, .95)]
    metrics = []
    for method, variation, confidence in options:
        actual = [HARMONY_CLASSES[row["truth"]] for row in cv]
        pred = [joint_harmony_choice(row["features"], row["scores"], method,
                                     variation, confidence) for row in cv]
        metrics.append({
            "method": method, "variation": variation, "confidence": confidence,
            "joint_accuracy": float(np.mean([a == b for a,b in zip(actual,pred,strict=True)])),
            "mode_accuracy": float(np.mean([a[0] == b[0] for a,b in zip(actual,pred,strict=True)])),
            "direction_accuracy": float(np.mean([(a[1] > 0) == (b[1] > 0)
                                                 for a,b in zip(actual,pred,strict=True)])),
        })
    selected = max(metrics, key=lambda m: (m["joint_accuracy"], m["mode_accuracy"],
                                           m["direction_accuracy"]))
    model.update(harmony_joint_method=selected["method"], harmony_variation=selected["variation"],
                 harmony_confidence=selected["confidence"], harmony_tuning_groups=groups,
                 harmony_tuning_count=len(records), harmony_cv=metrics)
    forest = fit_joint(records)
    for cls, pair in enumerate(HARMONY_CLASSES):
        exported = []
        for estimator in forest.estimators_:
            tree = estimator.tree_
            values = tree.value[:, 0]
            class_index = list(forest.classes_).index(cls)
            score = values[:, class_index] / np.maximum(values.sum(axis=1), 1e-12)
            exported.append([
                [columns[tree.feature[i]] if tree.feature[i] >= 0 else int(tree.feature[i]),
                 float(tree.threshold[i]), int(tree.children_left[i]), int(tree.children_right[i]),
                 float(score[i])] for i in range(tree.node_count)
            ])
        model["targets"][harmony_class_name(*pair)] = exported
    write_json(root / "harmony-tuning-cv.json", {"selected": selected, "options": metrics,
                                                "predictions": cv})
    print("Harmony joint tuning selection:", selected, flush=True)


def calibrate(root: Path) -> None:
    records = rows(root, "tune") + rows(root, "tune", active=True)
    groups = sorted({r["group"] for r in records})
    if len(groups) != 12 or len(records) != 12 * (22 + 20 + 13 + 12):
        raise ValueError(f"Expected all 12 tuning singers and 804 render views, got "
                         f"{len(groups)} and {len(records)}")
    folds = [set(groups[i::4]) for i in range(4)]
    print("Tuning-only group folds:", folds, flush=True)
    targets = (*EFFECTS, *PARAMETERS, "delay_peak_valid", "delay_whiten_valid")
    cv: dict[str, Any] = defaultdict(list)
    for fold, held in enumerate(folds):
        train = [r for r in records if r["group"] not in held]
        val = [r for r in records if r["group"] in held]
        for target in targets:
            x, y, indices = arrays(val, target)
            if len(y) == 0:
                continue
            forest = fit(train, target)
            pr = predict(forest, x, target)
            nearest = knn(train, target, x)
            _, ty, _ = arrays(train, target)
            prior_value = float(np.median(ty))
            for i, actual, pred, near in zip(indices, y, pr, nearest, strict=True):
                row = val[i]
                baseline = signal_estimates(row["features"]).get(target)
                cv[target].append({"group": row["group"],
                                   "label": row.get("sample_id", row["label"]),
                                   "view": row.get("view", "full"),
                                   "truth": float(actual), "forest": float(pred),
                                   "knn": float(near), "prior": prior_value, "signal": baseline,
                                   "echo": row["features"]["echo_ms"],
                                   "whiten": row["features"]["echo_whiten_ms"]})
        print("CV fold", fold, "complete", flush=True)
    model: dict[str, Any] = {
        "schema": SCHEMA, "features": sorted(records[0]["features"]), "targets": {},
        "thresholds": {}, "priors": {}, "target_methods": {}, "echo_fusion": "none",
        "tuning_groups": groups, "tuning_count": len(records),
        "tuning_full_count": 504, "tuning_active_count": 300, "cv": {},
    }
    for target in targets:
        data = cv[target]
        y = np.array([r["truth"] for r in data])
        signal_pred = np.array([r["signal"] for r in data], float)
        forest = np.array([r["forest"] for r in data])
        near = np.array([r["knn"] for r in data])
        prior = np.array([r["prior"] for r in data])
        if target in BINARY:
            thresholds = np.arange(.15, .76, .05)
            threshold = float(max(thresholds, key=lambda t: f1(y, forest >= t)))
            method = "forest"
            scores = {"forest": f1(y, forest >= threshold), "knn": f1(y, near >= .5),
                      "prior": f1(y, prior >= .5)}
            if np.isfinite(signal_pred).all():
                scores["signal"] = f1(y, signal_pred >= .5)
                if target in EFFECTS and scores["signal"] > scores["forest"]:
                    method, threshold = "signal", .5
            if target not in EFFECTS:
                # Parameter switches are evaluated at the documented 0.5 decision boundary.
                threshold = .5
                scores["forest"] = f1(y, forest >= .5)
            model["thresholds"][target] = threshold
        else:
            scores = {"forest": float(np.mean(abs(forest - y))),
                      "knn": float(np.mean(abs(near - y))),
                      "prior": float(np.mean(abs(prior - y)))}
            if np.isfinite(signal_pred).all():
                scores["signal"] = float(np.mean(abs(signal_pred - y)))
            method = min((k for k in scores if k != "knn"), key=scores.__getitem__)
            if target == "delay_ms":
                gate = {r["label"]: r["forest"] for r in cv["delay_peak_valid"]}
                whiten_gate = {r["label"]: r["forest"] for r in cv["delay_whiten_valid"]}
                direct_prob = np.array([gate[r["label"]] for r in data])
                whiten_prob = np.array([whiten_gate[r["label"]] for r in data])
                fused = np.where(direct_prob >= .5, [r["echo"] for r in data], forest)
                scores["fused"] = float(np.mean(abs(fused - y)))
                dual = np.where((whiten_prob > direct_prob) & (whiten_prob >= .5),
                                [r["whiten"] for r in data], fused)
                scores["dual"] = float(np.mean(abs(dual - y)))
                best_fusion = min(("fused", "dual"), key=scores.__getitem__)
                if scores[best_fusion] < scores[method]:
                    method = "forest"
                    model["echo_fusion"] = best_fusion
        model["cv"][target] = {"method": method, "scores": scores, "n": len(data)}
        model["target_methods"][target] = method
        _, ty, _ = arrays(records, target)
        model["priors"][target] = float(np.median(ty))
        model["targets"][target] = forest_json(fit(records, target), target)
        print(target, method, scores, flush=True)
    calibrate_harmony(root, records, model)
    write_json(root / "tuning-cv.json", cv)
    write_json(root / "calibration.json", model)


def score(
    root: Path, split: str, separated: bool, paired: bool = False, active: bool = False,
) -> None:
    model = json.loads((root / "calibration.json").read_text())
    data = rows(root, split, separated, active)
    if split != "tune" and {r["group"] for r in data} & set(
        model["tuning_groups"] + model.get("harmony_tuning_groups", [])
    ):
        raise ValueError("Held-out singer leakage")
    if paired:
        labels = {r["label"] for r in rows(root, split, separated=True)}
        data = [r for r in data if r["label"] in labels]
    expected = (
        25 if paired or separated else
        300 if active and split == "tune" else {"tune": 504, "test": 168, "phrases": 98}[split]
    )
    if len(data) != expected:
        raise ValueError(f"Expected {expected} clips for {split}, found {len(data)}")
    results = []
    for row in data:
        f, truth = row["features"], row["truth"]
        dsp = signal_estimates(f)
        calibrated = calibrated_estimates(f, model)
        for target, actual in truth.items():
            if target not in calibrated and target != "harmony_interval":
                continue
            pred = calibrated.get(target)
            if pred is None:
                continue
            threshold = model["thresholds"].get(target, .5)
            item = {
                "label": row["label"], "audio": row["audio"], "engine": row["engine"],
                "group": row["group"], "view": row.get("view", "full"),
                "target": target, "truth": actual,
                "signal": dsp.get(target), "prior": model["priors"].get(target),
                "calibrated": pred, "threshold": threshold,
                "detected": int(pred >= threshold) if target in BINARY else "",
            }
            if target == "harmony_interval":
                truth_scale = truth["harmony_scale"] >= .5
                cal_mode_match = (calibrated["harmony_scale"] >= .5) == truth_scale
                dsp_mode_match = (dsp["harmony_scale"] >= .5) == truth_scale
                joint = {
                    **item, "target": "harmony_mode_interval_joint", "truth": 1.0,
                    "signal": float(dsp_mode_match and dsp[target] == actual),
                    "calibrated": float(cal_mode_match and pred == actual),
                    "threshold": .5, "detected": int(cal_mode_match and pred == actual),
                }
                results.append(joint)
                # A scale step and a semitone are not interchangeable units. Report
                # conditional numeric error only when mode matches; count joint misses above.
                item["target"] = ("harmony_interval_steps" if truth_scale else
                                  "harmony_interval_semitones")
                if not cal_mode_match:
                    item["calibrated"] = None
                if not dsp_mode_match:
                    item["signal"] = None
            results.append(item)
    tag = split + ("-separated" if separated else "-paired-clean" if paired else
                   "-active" if active else "")
    with (root / f"{tag}-per-item.csv").open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    summary: dict[str, Any] = {}
    for engine in ("all", "au", "pb"):
        group_results = [r for r in results if engine == "all" or r["engine"] == engine]
        for target in sorted({str(r["target"]) for r in group_results}):
            same = [r for r in group_results if r["target"] == target]
            y = np.array([r["truth"] for r in same], float)
            row_summary: dict[str, Any] = {"n": len(same)}
            for method in ("signal", "prior", "calibrated"):
                p = np.array([r[method] for r in same], float)
                valid = np.isfinite(p)
                if not valid.any():
                    continue
                if target in BINARY:
                    thresholds = np.array([r["threshold"] for r in same]) if (
                        method == "calibrated"
                    ) else .5
                    decision = p >= thresholds
                    errors = (decision != y).astype(float)
                    row_summary[method] = {
                        "n_valid": int(valid.sum()),
                        "f1": f1(y[valid], decision[valid]),
                        "accuracy": float(1 - errors[valid].mean()),
                        "tp": int(np.sum((y == 1) & decision & valid)),
                        "fp": int(np.sum((y == 0) & decision & valid)),
                        "fn": int(np.sum((y == 1) & ~decision & valid)),
                        "std_error": float(errors[valid].std()),
                    }
                else:
                    errors = abs(p[valid] - y[valid])
                    row_summary[method] = {
                        "n_valid": int(valid.sum()),
                        "mae": float(errors.mean()), "sd_abs_error": float(errors.std()),
                        "median_abs_error": float(np.median(errors)),
                        "max_abs_error": float(errors.max()),
                    }
            summary[f"{engine}/{target}"] = row_summary
    write_json(root / f"{tag}-summary.json", summary)
    print(tag, len(data), "clips;", len(results), "measurements", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=("extract", "calibrate", "score"))
    parser.add_argument("--split", choices=("tune", "test", "phrases"), default="tune")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--separated", action="store_true")
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--active", action="store_true", help="Use fixed unpadded excerpt views")
    args = parser.parse_args()
    if args.action == "extract":
        collect(args.root, args.split, args.workers, args.active)
    elif args.action == "calibrate":
        calibrate(args.root)
    else:
        score(args.root, args.split, args.separated, args.paired, args.active)


if __name__ == "__main__":
    main()
