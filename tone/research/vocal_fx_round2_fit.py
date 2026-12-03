"""Fit only on the new tuning singers; score frozen paired predictions by singer."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from research.evaluate_vocal_fx import f1, forest_json
from research.render_vocal_fx import hash_file
from vocal_fx import EFFECTS, HARMONY_CLASSES
from vocal_fx_refinement import (
    dry_ratio,
    harmony_histogram_scores,
    harmony_mode_evidence,
    head_predict,
    refine,
)

TARGETS = ("eq", "tune", "eq_tilt_db", "eq_shelf_hz", "tune_strength", "delay_feedback",
           "reverb_pre_ms", "chorus_width", "comp_amount")
PRESENCE = ("eq", "tune")


def load_rows(root: Path, split: str, domains: tuple[str, ...]) -> list[dict[str, Any]]:
    rows = [json.loads(p.read_text()) for domain in domains
            for p in sorted((root / "features" / split / domain).glob("*/*/*.json"))]
    if not rows or any(r["split"] != split for r in rows):
        raise ValueError(f"Missing or inconsistent {split} rows")
    for r in rows:
        if r["truth"]["eq"]:
            r["truth"].setdefault("eq_shelf_hz", 4420.)
        r["baseline"].setdefault("eq_shelf_hz", 4420.)
    return rows


def prior(train: list[dict[str, Any]]) -> dict[str, Any]:
    dry = [r for r in train if not any(r["truth"][e] for e in EFFECTS)]
    inputs = sorted(k for k in dry[0]["extra"] if k.startswith("ltas_")
                    and int(k.split("_")[1]) < 2500 and k.endswith(("mean", "50")))
    outputs = sorted(k for k in dry[0]["extra"] if k.startswith("ltas_")
                     and int(k.split("_")[1]) >= 2500)
    x = np.array([[r["extra"][k] for k in inputs] for r in dry])
    y = np.array([[r["extra"][k] for k in outputs] for r in dry])
    center, intercept = x.mean(axis=0), y.mean(axis=0)
    x, y = x-center, y-intercept
    # Regularize strongly: the dry pool is singer-disjoint but small.
    coefficients = np.linalg.solve(x.T @ x + 400*np.eye(x.shape[1]), x.T @ y)
    return {"inputs": inputs, "outputs": outputs, "center": center.tolist(),
            "intercept": intercept.tolist(), "coefficients": coefficients.tolist()}


def evidence(row: dict[str, Any], dry: dict[str, Any]) -> dict[str, float]:
    return {**row["features"], **row["extra"], **dry_ratio(row["extra"], dry),
            **{f"base_{k}": v for k, v in row["baseline"].items()}}


def feature_families(f: dict[str, float], target: str) -> dict[str, list[str]]:
    if target.startswith("eq"):
        ratio = sorted(k for k in f if k.startswith("ratio_"))
        broad = sorted(k for k in f if k.startswith("ltas_"))
        return {"ratio": ratio, "ratio-ltas": ratio + broad,
                "ratio-fusion": ratio + broad + ["base_eq", "base_eq_tilt_db", "pitch_50"]}
    if target.startswith("tune"):
        grid = sorted(k for k in f if k.startswith("grid_"))
        return {"grid": grid, "grid-fusion": grid + [
            "base_tune", "base_tune_strength", "pitch_grid_fraction", "cents_50",
            "pitch_motion_50", "pitch_quality_50", "pitch_50"]}
    prefixes = {
        "delay_feedback": ("echo_", "base_delay", "tail_"),
        "reverb_pre_ms": ("tail_", "rt60_", "side_attack_", "base_reverb"),
        "chorus_width": ("width_", "channel_", "base_chorus", "interval_"),
        "comp_amount": ("level_", "crest_", "base_comp", "dynamic_range"),
    }[target]
    return {"acoustic": sorted(k for k in f if k.startswith(prefixes))}


def fit_head(
    x: np.ndarray, y: np.ndarray, names: list[str], target: str, method: str
) -> dict[str, Any]:
    limits = [0., 1.] if target in PRESENCE else [float(y.min()), float(y.max())]
    head: dict[str, Any] = {"features": names, "range": limits, "method": method}
    if method.startswith("ridge"):
        alpha = float(method.split("-")[1])
        center = x.mean(axis=0)
        scale = np.maximum(x.std(axis=0), .001)
        x = (x-center)/scale
        intercept = np.mean(y)
        weights = np.linalg.solve(x.T @ x + alpha*np.eye(x.shape[1]), x.T @ (y-intercept))
        head.update(center=center.tolist(), scale=scale.tolist(),
                    weights=weights.tolist(), intercept=float(intercept))
    else:
        ensemble = importlib.import_module("sklearn.ensemble")
        model = (
            ensemble.ExtraTreesClassifier(n_estimators=48, max_depth=5, min_samples_leaf=3,
                                          max_features=.8, random_state=281,
                                          class_weight="balanced", n_jobs=1)
            if target in PRESENCE else
            ensemble.ExtraTreesRegressor(n_estimators=48, max_depth=5, min_samples_leaf=3,
                                         max_features=.8, random_state=281, n_jobs=1)
        )
        model.fit(x, y)
        head["trees"] = forest_json(model, target)
    return head


def numeric_score(y: np.ndarray, p: np.ndarray, target: str, threshold: float) -> float:
    return f1(y, p >= threshold) if target in PRESENCE else -float(np.mean(abs(y-p)))


def domain_score(
    rows: list[dict[str, Any]], pred: list[float], target: str, threshold: float
) -> float:
    domains = sorted({r["domain"] for r in rows})
    per = []
    for domain in domains:
        sel = np.array([r["domain"] == domain for r in rows])
        y = np.asarray([r["truth"][target] for r in rows])[sel]
        p = np.asarray(pred)[sel]
        per.append(numeric_score(y, p, target, threshold))
    return float(np.mean(per))


def harmony_policy(
    rows: list[dict[str, Any]], known: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    subset = [r for r in rows if r["truth"]["harmony"]]
    scores = [harmony_histogram_scores(np.asarray(r["hist"]), r["key"] if known else None,
                                       r.get("key_mode", "major"))
              for r in subset]
    truth = [(int(r["truth"]["harmony_scale"]), int(r["truth"]["harmony_interval"]))
             for r in subset]
    old = [(int(r["baseline"]["harmony_scale"]), int(r["baseline"]["harmony_interval"]))
           for r in subset]
    diatonic = np.array([t[0] == 1 for t in truth])
    minor = np.array([r.get("key_mode") == "minor" for r in subset])
    major = diatonic & ~minor

    def metrics(predicted: list[tuple[int, int]]) -> dict[str, float]:
        correct = np.array([p == t for p,t in zip(predicted, truth, strict=True)])
        results = {"joint": float(correct.mean()),
                   "major_joint": float(correct[major].mean()),
                   "chromatic_joint": float(correct[~diatonic].mean())}
        if minor.any():
            results["minor_joint"] = float(correct[minor].mean())
        return results

    baseline = metrics(old)
    results: list[dict[str, Any]] = [{"enabled": False, **baseline}]
    for variation in (.025, .05, .08, .12):
        for support in (.35, .5, .65):
            for margin in (.0, .03, .07):
                proposed = []
                for s, current in zip(scores, old, strict=True):
                    chromatic = max(s[f"hist_0_{i}"] for m, i in HARMONY_CLASSES if not m)
                    scale = max((i for m, i in HARMONY_CLASSES if m),
                                key=lambda i: s[f"hist_1_{i}"])
                    value = s[f"hist_1_{scale}"]
                    if (s[f"hist_1_{scale}_change"] >= variation and value >= support
                            and value > max(chromatic, s[f"hist_{current[0]}_{current[1]}"])
                            + margin):
                        proposed.append((1, scale))
                    else:
                        proposed.append(current)
                results.append({"enabled": True, **metrics(proposed), "variation": variation,
                                "support": support, "margin": margin})
    # Second family: mode classifier restricted to the original signed interval family.
    # Cross-validation prevents a singer's degree and pitch errors leaking across folds.
    mode_rows = [harmony_mode_evidence(s, r["baseline"])
                 for s,r in zip(scores, subset, strict=True)]
    names = sorted(mode_rows[0][0])
    x = np.array([[r[0][name] for name in names] for r in mode_rows])
    y = np.array([t[0] for t in truth])
    groups = sorted({r["group"] for r in subset})
    for method in ("ridge-10", "ridge-100", "forest"):
        pred = np.zeros(len(subset))
        for fold in range(3):
            held = set(groups[fold::3])
            train = np.array([r["group"] not in held for r in subset])
            head = fit_head(x[train], y[train], names, "tune", method)
            pred[~train] = [head_predict(mode_rows[i][0], head)
                            for i in np.flatnonzero(~train)]
        for to_scale in np.arange(.25, .81, .05):
            for to_chromatic in np.arange(.15, to_scale+.001, .05):
                proposed = []
                for i, score in enumerate(pred):
                    mode = int(score >= (to_chromatic if old[i][0] else to_scale))
                    proposed.append(old[i] if mode == old[i][0] else
                                    (mode, mode_rows[i][2] if mode else mode_rows[i][1]))
                results.append({"enabled": True, "classifier": method,
                                "to_scale": float(to_scale),
                                "to_chromatic": float(to_chromatic), **metrics(proposed)})
    chosen = max((r for r in results if r["major_joint"] >= baseline["major_joint"]
                  and r.get("minor_joint", 0) >= baseline.get("minor_joint", 0)
                  and r["chromatic_joint"] >= baseline["chromatic_joint"]),
                 key=lambda r: r["joint"])
    if "classifier" in chosen:
        chosen = {**chosen, "head": fit_head(x, y, names, "tune", chosen["classifier"])}
    return chosen, results


def calibrate(root: Path, base_path: Path, clean_only: bool) -> None:
    domains = ("clean",) if clean_only else ("clean", "paired", "separated")
    rows = load_rows(root, "tune", domains)
    expected = 612 if clean_only else 612 + 162
    groups = sorted({r["group"] for r in rows})
    if len(rows) != expected or len(groups) != 9:
        raise ValueError(f"Expected {expected} rows from 9 tuning singers, got {len(rows)}")
    base_hash = hash_file(base_path)
    if any(r["base_sha256"] != base_hash for r in rows):
        raise ValueError("Baseline identity mismatch")
    base = json.loads(base_path.read_text())
    head_results: dict[str, Any] = {}
    chosen: dict[str, Any] = {}
    thresholds = dict(base["thresholds"])
    dry = prior(rows)
    all_evidence = [evidence(r, dry) for r in rows]
    for target in TARGETS:
        subset = [r for r in rows if target in r["truth"]]
        families = feature_families(all_evidence[0], target)
        predictions: dict[str, list[float]] = {
            f"{family}:{method}": [] for family in families
            for method in ("ridge-10", "ridge-100", "forest")
        }
        held_out = []
        for fold in range(3):
            held = set(groups[fold::3])
            train = [r for r in rows if r["group"] not in held]
            dry_fold = prior(train)
            tr = [r for r in train if target in r["truth"]]
            va = [r for r in subset if r["group"] in held]
            held_out.extend(va)
            train_x = [evidence(r, dry_fold) for r in tr]
            val_x = [evidence(r, dry_fold) for r in va]
            y = np.asarray([r["truth"][target] for r in tr])
            for family, names in families.items():
                x = np.array([[e[k] for k in names] for e in train_x])
                for method in ("ridge-10", "ridge-100", "forest"):
                    head = fit_head(x, y, names, target, method)
                    predictions[f"{family}:{method}"].extend(
                        head_predict(e, head) for e in val_x)
        old_threshold = float(thresholds.get(target, .5))
        base_score = domain_score(held_out, [r["baseline"][target] for r in held_out],
                                  target, old_threshold)
        results: list[dict[str, Any]] = [
            {"method": "baseline", "score": base_score, "threshold": old_threshold}
        ]
        for name, pred in predictions.items():
            candidates = np.arange(.1, .81, .05) if target in PRESENCE else [.5]
            for t in candidates:
                score = domain_score(held_out, pred, target, float(t))
                results.append({"method": name, "score": score, "threshold": float(t)})
        winner = max(results, key=lambda r: r["score"])
        gain_margin = .015 if target in PRESENCE else .02 * abs(base_score)
        if winner["score"] <= base_score + gain_margin:
            winner = results[0]
        if winner["method"] != "baseline":
            family, method = winner["method"].split(":")
            names = families[family]
            x = np.array([[e[k] for k in names] for r,e in zip(rows, all_evidence, strict=True)
                          if target in r["truth"]])
            y = np.asarray([r["truth"][target] for r in subset])
            chosen[target] = fit_head(x, y, names, target, method)
            if target in PRESENCE:
                thresholds[target] = winner["threshold"]
        head_results[target] = {"baseline": base_score, "winner": winner,
                                "candidates": results}
        print(target, winner, "baseline", base_score, flush=True)
    known, known_results = harmony_policy(rows, True)
    unknown, unknown_results = harmony_policy(rows, False)
    print("Harmony known", {k: v for k,v in known.items() if k != "head"},
          "unknown", {k: v for k,v in unknown.items() if k != "head"}, flush=True)
    model = {
        "schema": 4, "base": base, "base_sha256": base_hash, "heads": chosen,
        "dry_prior": dry, "thresholds": thresholds,
        "harmony_known": known, "harmony_unknown": unknown,
        "tuning_groups": groups, "tuning_count": len(rows), "domains": list(domains),
        "tuning_source_sha256": sorted({r["source_sha256"] for r in rows}),
    }
    name = "clean-only-guarded" if clean_only else "v4"
    model_path = root / f"calibration-{name}.json"
    with model_path.open("x") as stream:
        json.dump(model, stream, separators=(",", ":"), allow_nan=False)
    digest = hash_file(model_path)
    with (root / f"freeze-{name}.json").open("x") as stream:
        json.dump({"model_sha256": digest,
                   "frozen_at": datetime.datetime.now(datetime.UTC).isoformat(),
                   "tuning_groups": groups,
                   "tuning_rows": [{"label": r["label_sha256"], "audio": r["audio_sha256"],
                                    "domain": r["domain"]} for r in rows],
                   "source_files": {str(p): hash_file(p) for p in (
                       Path(__file__), Path(__file__).parents[1] / "vocal_fx_refinement.py",
                       Path(__file__).parents[1] / "vocal_fx.py")}},
                  stream, indent=2)
    (root / f"cv-{name}.json").write_text(json.dumps({
        "heads": head_results, "harmony_known": known_results, "harmony_unknown": unknown_results,
        "selection": "three singer-group folds; equal domain scores; 1.5 pp or 2% relative gate",
        "model_sha256": digest,
    }, indent=2) + "\n")


def score_rows(
    rows: list[dict[str, Any]], model: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    out = []
    for row in rows:
        base = {**row["baseline"]}
        base.setdefault("eq_shelf_hz", 4420.)
        if row["truth"]["eq"]:
            row["truth"].setdefault("eq_shelf_hz", 4420.)
        hist = np.asarray(row["hist"])
        key_mode = row.get("key_mode", "major")
        prediction, _ = refine(row["features"], row["extra"], hist, base, model,
                               row["key"], key_mode)
        unknown, _ = refine(row["features"], row["extra"], hist, base, model, None)
        out.append({k: row[k] for k in ("group", "domain", "engine", "truth", "label", "key")}
                   | {"before": base, "after": prediction, "after_unknown": unknown,
                      "key_mode": key_mode})
    targets = (*EFFECTS, *TARGETS[2:], "harmony_joint", "harmony_major", "harmony_minor",
               "harmony_mode", "harmony_joint_unknown")
    summaries: dict[str, Any] = {}

    partitions = [(d, [r for r in out if r["domain"] == d])
                  for d in sorted({r["domain"] for r in out})]
    partitions += [(f"{domain}/{engine}", [r for r in data if r["engine"] == engine])
                   for domain,data in partitions
                   for engine in sorted({r["engine"] for r in data})]
    for domain, data in partitions:
        summary: dict[str, Any] = {}
        for target in targets:
            subset = [r for r in data if
                      (r["truth"].get("harmony", 0) if target.startswith("harmony_")
                       else target in r["truth"])]
            if target == "harmony_major":
                subset = [r for r in subset if r["truth"]["harmony_scale"] == 1
                          and r["key_mode"] == "major"]
            if target == "harmony_minor":
                subset = [r for r in subset if r["truth"]["harmony_scale"] == 1
                          and r["key_mode"] == "minor"]
            if not subset:
                continue
            def values(rs: list[dict[str, Any]], target: str = target) -> tuple[float, float]:
                if target.startswith("harmony_"):
                    kind = "after_unknown" if target == "harmony_joint_unknown" else "after"
                    scores = []
                    for method in ("before", kind):
                        correct = []
                        for r in rs:
                            truth = r["truth"]
                            p = r[method]
                            mode = p["harmony_scale"] == truth["harmony_scale"]
                            correct.append(mode if target in ("harmony_mode", "harmony_major",
                                                              "harmony_minor")
                                           else mode and p["harmony_interval"]
                                           == truth["harmony_interval"])
                        scores.append(float(np.mean(correct)))
                    return scores[0], scores[1]
                y = np.asarray([r["truth"][target] for r in rs])
                pred = [np.asarray([r[k][target] for r in rs]) for k in ("before", "after")]
                if target in EFFECTS:
                    return (f1(y, pred[0] >= model["base"]["thresholds"].get(target, .5)),
                            f1(y, pred[1] >= model["thresholds"].get(target, .5)))
                return float(np.mean(abs(y-pred[0]))), float(np.mean(abs(y-pred[1])))
            before, after = values(subset)
            higher = target in EFFECTS or target.startswith("harmony_")
            groups = sorted({r["group"] for r in subset})
            by_group = {g: [r for r in subset if r["group"] == g] for g in groups}
            rng = np.random.default_rng(261203)
            delta = []
            for _ in range(1000):
                batch = [r for g in rng.choice(groups, size=len(groups)) for r in by_group[g]]
                b,a = values(batch)
                delta.append((a-b) if higher else (b-a))
            summary[target] = {"n": len(subset), "groups": len(groups), "before": before,
                               "after": after, "improvement": (after-before if higher else
                                                               before-after),
                               "paired_group_ci95": np.percentile(delta, [2.5,97.5]).tolist(),
                               "per_group": {g: values(rs) for g,rs in by_group.items()}}
            summary[target]["group_sd_before"] = float(np.std(
                [values(rs)[0] for rs in by_group.values()]))
            summary[target]["group_sd_after"] = float(np.std(
                [values(rs)[1] for rs in by_group.values()]))
            if target in EFFECTS:
                actual = np.array([bool(r["truth"][target]) for r in subset])
                for label, thresholds in (("before", model["base"]["thresholds"]),
                                          ("after", model["thresholds"])):
                    pred = np.array([r[label][target] >= thresholds.get(target, .5)
                                     for r in subset])
                    summary[target][f"{label}_confusion"] = {
                        "tp": int((actual & pred).sum()), "fp": int((~actual & pred).sum()),
                        "fn": int((actual & ~pred).sum()), "tn": int((~actual & ~pred).sum()),
                    }
        summaries[domain] = summary
    return out, summaries


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("calibration", type=Path)
    p.add_argument("action", choices=("fit", "score", "export-tune"))
    p.add_argument("--clean-only", action="store_true")
    args = p.parse_args()
    if args.action == "export-tune":
        model = json.loads(args.calibration.read_text())
        digest = hash_file(args.calibration)
        frozen = json.loads((args.root / "freeze-v4.json").read_text())
        if model["schema"] != 4 or digest != frozen["model_sha256"]:
            raise ValueError("Expected frozen schema-4 research calibration")
        model["heads"] = {k: model["heads"][k] for k in ("tune", "tune_strength")}
        model["thresholds"] = {**model["base"]["thresholds"], "tune": model["thresholds"]["tune"]}
        model["harmony_known"] = {"enabled": False}
        model["harmony_unknown"] = {"enabled": False}
        model["source_calibration_sha256"] = digest
        model["validated_domain"] = (
            "seven-second separated vocal phrases; opt-in Tune presence and attack only"
        )
        target = args.root / "calibration-tune-separated-v4.json"
        with target.open("x") as stream:
            json.dump(model, stream, separators=(",", ":"), allow_nan=False)
    elif args.action == "fit":
        calibrate(args.root, args.calibration, args.clean_only)
    else:
        model = json.loads(args.calibration.read_text())
        if model["schema"] != 4:
            raise ValueError("Expected frozen schema 4")
        domains = ("clean",) if args.clean_only else ("clean", "paired", "separated")
        rows = load_rows(args.root, "test", domains)
        if set(model["tuning_groups"]) & {r["group"] for r in rows}:
            raise ValueError("Tuning/test singer overlap")
        if set(model["tuning_source_sha256"]) & {r["source_sha256"] for r in rows}:
            raise ValueError("Tuning/test source overlap")
        if any(r["base_sha256"] != model["base_sha256"] for r in rows):
            raise ValueError("Baseline identity mismatch")
        expected = 544 if args.clean_only else 544 + 144
        if len(rows) != expected:
            raise ValueError(f"Expected {expected} test rows, got {len(rows)}")
        before_hash = hashlib.sha256(args.calibration.read_bytes()).hexdigest()
        name = "clean-only-guarded" if args.clean_only else "v4"
        frozen = json.loads((args.root / f"freeze-{name}.json").read_text())
        if before_hash != frozen["model_sha256"]:
            raise ValueError("Calibration changed since freeze")
        items, scores = score_rows(rows, model)
        with (args.root / f"test-{name}-items.json").open("x") as f:
            json.dump(items, f, allow_nan=False)
        with (args.root / f"test-{name}-summary.json").open("x") as f:
            json.dump({"model_sha256": before_hash, "scores": scores}, f, indent=2)


if __name__ == "__main__":
    main()
