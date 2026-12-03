"""Fit partial-label, domain-balanced guitar FX models with frozen player splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from guitar_fx import CLASSES, NUMERIC, VERSION, features, predict, read_audio, rules
from research.guitar_fx_evaluate import TOLERANCE, validate_split
from research.guitar_fx_round2_data import (
    DURATION,
    FAMILIES,
    add_presence,
    read_au,
    validate_au_grid,
)

PRESENCE = tuple(f"presence_{name}" for name in FAMILIES)
DOMAINS = ("synthetic", "au", "separated")
CONTROL_PROBES = ("amp_gain_fraction", "amp_eq_dial_difference",
                  "cab_l_position", "cab_l_distance")


def synthetic(root: Path) -> list[dict[str, Any]]:
    cache = root/"round2"/"synthetic_features.json"
    if cache.exists():
        return json.loads(cache.read_text())  # type: ignore[no-any-return]
    rows = []
    for r in json.loads((root/"render_features.json").read_text()):
        vector, measurements = features(read_audio(Path(r["path"]), 0, DURATION))
        rows.append(add_presence(dict(r, domain="synthetic", features=vector,
                                      measurements=measurements)))
    cache.write_text(json.dumps(rows))
    return rows


def domain_weights(rows: list[dict[str, Any]], name: str | None = None) -> np.ndarray:
    keys = [(r["domain"], r["truth"][name] if name else "") for r in rows]
    counts: dict[tuple[str, Any], int] = {}
    for key in keys:
        counts[key] = counts.get(key, 0)+1
    w = np.asarray([1/counts[key] for key in keys])
    return w/w.mean()


def balanced(truth: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean([np.mean(predicted[truth == c] == c) for c in np.unique(truth)]))


def by_domain_score(rows: list[dict[str, Any]], name: str, pred: list[Any],
                    *, numeric: bool = False) -> float:
    real = np.asarray([r["truth"][name] for r in rows])
    guesses = np.asarray(pred)
    domain = np.asarray([r["domain"] for r in rows])
    scores = []
    for d in np.unique(domain):
        pick = domain == d
        scores.append(float(np.mean(np.abs(real[pick]-guesses[pick]))) if numeric else
                      balanced(real[pick], guesses[pick]))
    return float(np.mean(scores))


def baseline(row: dict[str, Any]) -> dict[str, Any]:
    if "measurements" not in row:
        return {}
    pred = rules(row["measurements"])
    pred.update({f"presence_{k}": "none" if pred[k] == "none" else "on" for k in FAMILIES})
    return pred


def solve(a: np.ndarray, y: np.ndarray, w: np.ndarray, reg: float) -> np.ndarray:
    return np.linalg.solve((a.T*w)@a + reg*np.eye(a.shape[1]), (a.T*w)@y)


def fit(rows: list[dict[str, Any]], use_sep: bool, nonlinear: bool) -> dict[str, Any]:
    train = [r for r in rows if r["split"] == "train" and "features" in r
             and (use_sep or r["domain"] != "separated")]
    tune = [r for r in rows if r["split"] == "tune" and "features" in r]
    x_raw = np.asarray([r["features"] for r in train])
    t_raw = np.asarray([r["features"] for r in tune])
    weights = domain_weights(train)
    mean = np.average(x_raw, axis=0, weights=weights)
    scale = np.maximum(np.sqrt(np.average((x_raw-mean)**2, axis=0, weights=weights)), .001)
    x, t = (np.clip((v-mean)/scale, -8, 8) for v in (x_raw, t_raw))
    representations = {"ridge": (np.c_[np.ones(len(x)), x], np.c_[np.ones(len(t)), t])}
    model: dict[str, Any] = {
        "version": VERSION, "mean": mean.tolist(), "scale": scale.tolist(), "features": [],
        "heads": {}, "active_heads": {}, "numeric": {}, "tuning": {},
        "round": 2, "window_seconds": DURATION,
        "training_domains": sorted({r["domain"] for r in train}),
    }
    if nonlinear:
        rng = np.random.default_rng(8201)
        p = rng.normal(size=(x.shape[1], 256))/np.sqrt(x.shape[1])
        phase = rng.uniform(0, 2*np.pi, len(p.T))
        xr, tr = (np.sqrt(2/p.shape[1])*np.cos(v@p+phase) for v in (x, t))
        representations["rbf_ridge"] = (np.c_[np.ones(len(xr)), xr],
                                        np.c_[np.ones(len(tr)), tr])
        model["rbf"] = {"matrix": p.tolist(), "phase": phase.tolist()}

    def select(name: str, *, active: bool = False, numeric: bool = False) -> dict[str, Any]:
        ti = [i for i, r in enumerate(train) if name in r["truth"]
              and (not active or r["truth"][name] != "none")]
        vi = [i for i, r in enumerate(tune) if name in r["truth"]
              and (not active or r["truth"][name] != "none")]
        tr = [train[i] for i in ti]
        va = [tune[i] for i in vi]
        if not tr or not va:
            raise ValueError(f"Insufficient training/tuning labels for {name}")
        records = []
        y = np.asarray([r["truth"][name] for r in tr])
        if not numeric:
            classes = sorted(set(y))
            if len(classes) == 1:
                return {"method": "constant", "value": str(classes[0])}
            targets = np.eye(len(classes))[[classes.index(v) for v in y]]
            w = domain_weights(tr, name)
        else:
            targets = y.astype(float)
            w = domain_weights(tr)

        def add(head: dict[str, Any], guesses: list[Any]) -> None:
            score = by_domain_score(va, name, guesses, numeric=numeric)
            records.append((score, head))

        if not active and name not in CONTROL_PROBES:
            guesses = [baseline(r)[name] for r in va]
            if numeric:
                guesses = np.clip(guesses, y.min(), y.max()).tolist()
            add({"method": "rules"}, guesses)
        if numeric:
            constant = float(np.median(y))
            add({"method": "constant", "value": constant}, [constant]*len(va))
        for method, (a, at) in representations.items():
            regs = (3., 30., 300.) if method == "ridge" else (.1, 1., 10.)
            for reg in regs:
                coef = solve(a[ti], targets, w, reg)
                fitted = at[vi]@coef
                if numeric:
                    guess = np.clip(fitted, y.min(), y.max()).tolist()
                    head = {"method": method, "weights": coef.tolist(), "regularization": reg}
                else:
                    guess = [str(classes[i]) for i in fitted.argmax(axis=1)]
                    head = {"method": method, "classes": [str(c) for c in classes],
                            "weights": coef.tolist(), "regularization": reg}
                add(head, guess)
        best = (min if numeric else max)(records, key=lambda record: record[0])
        key = name + ("_active" if active else "")
        model["tuning"][key] = [{"method": h["method"], "reg": h.get("regularization"),
                                 "score": s} for s, h in records]
        return (dict(best[1], min=float(y.min()), max=float(y.max()))
                if numeric else best[1])

    for name in CLASSES:
        if name in FAMILIES:
            model["heads"][f"presence_{name}"] = select(f"presence_{name}")
            model["active_heads"][name] = select(name, active=True)
        else:
            model["heads"][name] = select(name)
    for name in NUMERIC:
        if name == "pitch_semitones":
            model["numeric"][name] = {"method": "octave_class", "min": -12., "max": 12.}
        else:
            model["numeric"][name] = select(name, numeric=True)
    # A nominal AU gain-control fraction is not a cross-plugin physical distortion label.
    # Fit and test it separately, never publish it as a universal QC gain parameter.
    model["control_probes"] = {name: select(name, numeric=True) for name in CONTROL_PROBES}
    return model


def predictions(rows: list[dict[str, Any]], model: dict[str, Any]) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        fitted: dict[str, Any]
        if "error" in row:
            fitted = {}
        else:
            fitted, _ = predict(row["features"], model, row["measurements"])
            fitted.update({f"presence_{k}": "none" if fitted[k] == "none" else "on"
                           for k in FAMILIES})
        result.append({k: row.get(k) for k in ("id", "source", "case", "truth", "domain",
                                                "source_domain", "plugin", "si_sdr_db", "error")}
                      | {"rules": baseline(row), "trained": fitted})
    return result


def score(rows: list[dict[str, Any]], method: str) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for name in (*CLASSES, *PRESENCE):
        applicable = [r for r in rows if name in r["truth"]]
        if not applicable:
            continue
        classes = sorted({r["truth"][name] for r in applicable})
        # A one-sided reverb subtype score from AU bypass clips is not informative.
        if name == "reverb" and len(classes) == 1:
            continue
        by_class = {}
        for c in classes:
            subset = [r for r in applicable if r["truth"][name] == c]
            by_class[c] = {"n": len(subset),
                           "recall": sum(r[method].get(name) == c for r in subset)/len(subset)}
        summary[name] = {
            "accuracy": sum(r[method].get(name) == r["truth"][name]
                            for r in applicable)/len(applicable),
            "macro_recall": float(np.mean([v["recall"] for v in by_class.values()])),
            "per_class": by_class,
        }
    for name, tolerance in TOLERANCE.items():
        applicable = [r for r in rows if name in r["truth"]]
        if not applicable:
            continue
        valid = [r for r in applicable if name in r[method]]
        errors = [abs(r[method][name]-r["truth"][name]) for r in valid]
        family = NUMERIC[name][0]
        joint = []
        for row, error in zip(valid, errors, strict=True):
            # Reverb has an active-switch label but no synthetic subtype for AU renders.
            k = family if family in row["truth"] else f"presence_{family}"
            joint.append(error <= tolerance and row[method].get(k) == row["truth"].get(k))
        summary[name] = {
            "n": len(applicable), "n_predicted": len(valid),
            "mae": float(np.mean(errors)) if errors else None,
            "std_abs_error": float(np.std(errors)) if errors else None, "tolerance": tolerance,
            "within_tolerance": sum(e <= tolerance for e in errors)/len(applicable),
            "joint_family_and_tolerance": sum(joint)/len(applicable),
        }
    for label, heads in (("class", CLASSES), ("presence", PRESENCE)):
        macro = [summary[k]["macro_recall"] for k in heads if k in summary]
        summary[f"{label}_macro_mean"] = float(np.mean(macro))
        by_source = {}
        for source in sorted({r["source"] for r in rows}):
            hits = [r[method].get(k) == r["truth"][k] for r in rows if r["source"] == source
                    for k in heads if k in r["truth"] and k in summary]
            if hits:
                by_source[source] = float(np.mean(hits))
        values = list(by_source.values())
        summary[f"{label}_source_accuracy"] = {
            "mean": float(np.mean(values)), "std": float(np.std(values)),
            "min": min(values), "max": max(values), "per_source": by_source,
        }
    summary["n"] = len(rows)
    summary["failed"] = sum(bool(r["error"]) for r in rows)
    return summary


def assess(rows: list[dict[str, Any]], model: dict[str, Any]) -> tuple[Any, Any]:
    items = predictions(rows, model)
    domains = {d: [r for r in items if r["domain"] == d] for d in DOMAINS}
    domains.update({f"sep_{d}": [r for r in domains["separated"] if r["source_domain"] == d]
                    for d in ("au", "synthetic")})
    metrics = {d: {method: score(rs, method) for method in ("rules", "trained")}
               for d, rs in domains.items() if rs}
    return metrics, items


def evaluate_control_probes(rows: list[dict[str, Any]], model: dict[str, Any]) -> dict[str, Any]:
    by: dict[str, Any] = {}
    for name, head in model.get("control_probes", {}).items():
        eligible = [r for r in rows if name in r["truth"] and "features" in r]
        probe = dict(model, numeric=dict(model["numeric"], **{name: head}))
        by[name] = {}
        for d in DOMAINS:
            relevant = [r for r in eligible if r["domain"] == d]
            if not relevant:
                continue
            actual = np.asarray([r["truth"][name] for r in relevant])
            estimated = [predict(r["features"], probe, r["measurements"])[0][name]
                         for r in relevant]
            midpoint = {"amp_gain_fraction": .5, "amp_eq_dial_difference": 0.,
                        "cab_l_position": .5, "cab_l_distance": .25}[name]
            by[name][d] = {
                "n": len(actual), "constant_mae": float(np.mean(np.abs(actual-midpoint))),
                "fitted_mae": float(np.mean(np.abs(actual-estimated))),
            }
    return by


def validate_players(rows: list[dict[str, Any]]) -> None:
    validate_split(rows)
    players: dict[str, str] = {}
    for row in rows:
        player = row["source"].split("_")[0]
        if players.setdefault(player, row["split"]) != row["split"]:
            raise ValueError("Player appears in multiple splits")


def main(root: Path, *, no_sep: bool = False) -> None:
    exp = root/"round2"
    au = read_au(root)
    validate_au_grid(au, json.loads((root/"data/guitarset/manifest.json").read_text()))
    rows = synthetic(root) + au
    if not no_sep:
        rows += json.loads((exp/"separated_features.json").read_text())
    # Source player IDs must not cross splits even if excerpts have different filenames.
    validate_players(rows)
    tune = [r for r in rows if r["split"] == "tune"]
    test = [r for r in rows if r["split"] == "test"]
    if not no_sep:
        for split, expected in (("train", 120), ("tune", 40), ("test", 120)):
            count = sum(r["domain"] == "separated" and r["split"] == split for r in rows)
            if count != expected:
                raise ValueError(f"Expected {expected} separated {split} clips, got {count}")
    attempts = [("au_linear", False, False), ("au_rbf", False, True)]
    if not no_sep:
        attempts += [("sep_linear", True, False), ("sep_rbf", True, True)]
    models = {}
    tune_scores = {}
    directory = exp/("models-no-sep" if no_sep else "models")
    directory.mkdir(exist_ok=True)
    for name, sep, nonlinear in attempts:
        m = fit(rows, sep, nonlinear)
        tuning, _ = assess(tune, m)
        models[name] = m
        # Select the model only on mean presence-balanced recall across tuning domains.
        tune_scores[name] = float(np.mean(
            [d["trained"]["presence_macro_mean"] for key, d in tuning.items() if key in DOMAINS]))
        (directory/f"{name}.json").write_text(json.dumps(m))
        (directory/f"{name}-tune.json").write_text(json.dumps(tuning, indent=2))
        print(name, "tune", tune_scores[name], flush=True)
    winner = max(tune_scores, key=lambda k: tune_scores[k])
    selection = {"winner": winner, "tuning_scores": tune_scores}
    (directory/"selection.json").write_text(json.dumps(selection, indent=2))
    # Freeze the selection before examining any held-out predictions.
    models["round1"] = json.loads((root/"guitar_fx_model.json").read_text())
    for name, m in models.items():
        metrics, items = assess(test, m)
        (directory/f"{name}-test.json").write_text(json.dumps(metrics, indent=2))
        (directory/f"{name}-items.json").write_text(json.dumps(items, indent=2))
        probe = evaluate_control_probes(test, m)
        (directory/f"{name}-control-probe.json").write_text(json.dumps(probe, indent=2))
        print(name, "test", {k: round(d["trained"]["presence_macro_mean"], 4)
                            for k, d in metrics.items()}, flush=True)
    (directory/"selected-model.json").write_text(json.dumps(models[winner]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--no-sep", action="store_true")
    args = parser.parse_args()
    main(args.root, no_sep=args.no_sep)
