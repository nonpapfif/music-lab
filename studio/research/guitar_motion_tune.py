"""Tune physically constrained and logistic contour rankers without test access."""

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from research.guitar_legato_eval import protocol_windows
from research.guitar_technique import load, pairs, summarize

Record = dict[str, Any]
FEATURES = (
    "pitch",
    "duration",
    "initial",
    "rise",
    "fall",
    "range",
    "periodicity",
    "length",
    "monotonic",
    "settle",
    "apex_time",
    "return",
    "vib_amp",
    "vib_fit",
    "vib_cycles",
    "alternations",
    "attack",
    "attack_bright",
    "previous_gap",
    "previous_end_gap",
)


def table(
    items: list[Record], kind: str, tolerance: float
) -> tuple[np.ndarray, np.ndarray, int, float]:
    rows, labels = [], []
    number = 0
    for item in items:
        target = [r for r in item["reference"] if kind in r["kinds"]]
        number += len(target)
        chosen = {j for _, j in pairs(target, [r["note"] for r in item["motion"]], tolerance)}
        for j, row in enumerate(item["motion"]):
            rows.append([row["values"][f] for f in FEATURES])
            labels.append(j in chosen)
    return (
        np.asarray(rows),
        np.asarray(labels, dtype=bool),
        number,
        sum(i["seconds"] for i in items),
    )


def metrics(data: tuple[np.ndarray, np.ndarray, int, float], keep: np.ndarray) -> Record:
    _, y, number, seconds = data
    tp, fp = int(np.sum(keep & y)), int(np.sum(keep & ~y))
    return summarize([{"tp": tp, "fp": fp, "fn": number - tp, "seconds": seconds}])


def matrix(data: tuple[np.ndarray, np.ndarray, int, float]) -> Record:
    return dict(zip(FEATURES, data[0].T))


def policy_scores(f: Record, kind: str, policy: Record) -> np.ndarray:
    valid = (abs(f["initial"]) <= policy["anchor"]) & (f["periodicity"] >= policy["periodicity"])
    if kind == "vibrato":
        return (
            valid
            & (f["vib_amp"] >= policy["amp"])
            & (f["vib_fit"] >= policy["fit"])
            & (f["vib_cycles"] >= policy["cycles"])
            & (f["alternations"] >= policy["alternations"])
        )
    if kind == "bend":
        amount = np.round(f["high"] if "high" in f else f["rise"] + f["initial"])
        rise = f["rise"]
        high = rise + f["initial"]
        return (
            valid
            & (rise >= policy["rise"])
            & (amount >= 1)
            & (amount <= 2)
            & (abs(high - amount) <= policy["target_error"])
            & (f["fall"] <= 0.3)
            & (f["apex_time"] >= policy["apex"])
            & (f["attack"] >= policy["attack"])
            & ((f["return"] <= 0.3) | (abs(f["return"] - amount) <= 0.3))
        )
    if kind == "slide":
        return (
            valid
            & (f["range"] >= policy["range"])
            & (f["monotonic"] >= policy["monotonic"])
            & (f["apex_time"] <= policy["apex"])
            & (f["attack"] >= policy["attack"])
        )
    raise ValueError(kind)


def physical_grid(kind: str) -> list[Record]:
    common = {"anchor": [0.2, 0.35, 0.55], "periodicity": [0.93, 0.97, 0.99]}
    all_options: dict[str, dict[str, list[float]]] = {
        "vibrato": {
            "amp": [0.05, 0.075, 0.10, 0.15, 0.22, 0.3],
            "fit": [0.55, 0.7, 0.82, 0.9],
            "cycles": [2.25, 3, 4],
            "alternations": [0.55, 0.75, 0.9],
        },
        "bend": {
            "rise": [0.5, 0.7, 0.85],
            "target_error": [0.15, 0.25, 0.4],
            "apex": [0.06, 0.12, 0.20],
            "attack": [-6, 0, 6, 12],
        },
        "slide": {
            "range": [1.0, 1.5, 2.0, 2.5, 3.0],
            "monotonic": [0.5, 0.7, 0.85],
            "apex": [0.15, 0.3, 0.5],
            "attack": [-6, 0, 6],
        },
    }
    grid = {**common, **all_options[kind]}
    return [dict(zip(grid, values)) for values in itertools.product(*grid.values())]


def tune(root: Path, output: Path) -> None:
    all_cohorts = {name: load(root / name) for name in ("tune-idmt", "tune-p1-di", "tune-p1-amp")}
    result = {}
    for kind in ("bend", "slide", "vibrato"):
        cohorts = {
            name: table(items, kind, 0.05 if name == "tune-idmt" else 0.1)
            for name, items in all_cohorts.items()
        }
        mats = {name: matrix(d) for name, d in cohorts.items()}
        best: Record = {"policy": None, "rank": [-1, -1]}
        unrestricted: Record = {"policy": None, "rank": [-1, -1]}
        logistic_best: Record = {"rank": [-1, -1]}

        def assess(
            predictions: Record,
            cohorts: dict[str, tuple[np.ndarray, np.ndarray, int, float]] = cohorts,
        ) -> tuple[Record, list[float], bool]:
            stats = {k: metrics(d, predictions[k]) for k, d in cohorts.items()}
            positives = [v for k, v in stats.items() if cohorts[k][2]]
            rank = [min(v["f1"] for v in positives), sum(v["f1"] for v in positives)]
            gate = all(
                v["precision"] >= 0.90 if cohorts[k][2] else v["fp_per_min"] <= 0.5
                for k, v in stats.items()
            )
            return stats, rank, gate

        for p in physical_grid(kind):
            stats, rank, gate = assess({k: policy_scores(f, kind, p) for k, f in mats.items()})
            if rank > unrestricted["rank"]:
                unrestricted = {"policy": p, "rank": rank, "metrics": stats}
            if gate and rank > best["rank"]:
                best = {"policy": p, "rank": rank, "metrics": stats}
        x = np.concatenate([d[0] for d in cohorts.values()])
        y = np.concatenate([d[1] for d in cohorts.values()]).astype(float)
        location = np.median(x, axis=0)
        scale = np.maximum(np.std(x, axis=0), 0.001)

        def transform(
            x: np.ndarray, location: np.ndarray = location, scale: np.ndarray = scale
        ) -> np.ndarray:
            z = np.clip((x - location) / scale, -6, 6)
            return np.column_stack((np.ones(len(z)), z))

        z = transform(x)
        weight = np.where(y > 0, 0.5 / max(1, np.sum(y)), 0.5 / max(1, np.sum(1 - y)))
        for reg in (0.001, 0.01, 0.1):

            def loss(
                w: np.ndarray,
                z: np.ndarray = z,
                weight: np.ndarray = weight,
                y: np.ndarray = y,
                reg: float = reg,
            ) -> tuple[float, np.ndarray]:
                pred = z @ w
                penalty = np.r_[0.0, w[1:]]
                return (
                    float(
                        np.sum(weight * (np.logaddexp(0, pred) - y * pred))
                        + reg * np.sum(penalty**2)
                    ),
                    z.T @ (weight * (expit(pred) - y)) + 2 * reg * penalty,
                )

            fit = minimize(loss, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B")
            preds = {k: expit(transform(d[0]) @ fit.x) for k, d in cohorts.items()}
            for th in np.linspace(0.5, 0.999, 201):
                stats, rank, gate = assess({k: a >= th for k, a in preds.items()})
                if gate and rank > logistic_best["rank"]:
                    logistic_best = {
                        "rank": rank,
                        "threshold": float(th),
                        "regularization": reg,
                        "metrics": stats,
                        "location": location.tolist(),
                        "scale": scale.tolist(),
                        "weights": fit.x.tolist(),
                    }
        result[kind] = {"physical": best, "unconstrained": unrestricted, "logistic": logistic_best}
        print(kind, result[kind], flush=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def extended_tune(root: Path, output: Path) -> None:
    result = {}
    for kind in ("bend", "vibrato"):
        cohorts = {
            n: table(load(root / n), kind, 0.05 if n == "tune-idmt" else 0.1)
            for n in ("tune-idmt", "tune-p1-di", "tune-p1-amp")
        }
        mats = {k: matrix(d) for k, d in cohorts.items()}
        best: Record = {"rank": [-1, -1]}
        unconstrained: Record = {"rank": [-1, -1]}
        if kind == "bend":
            params = (
                "anchor",
                "periodicity",
                "rise",
                "target_error",
                "slow",
                "return_error",
                "attack",
            )
            combinations = itertools.product(
                (0.2, 0.35, 0.55),
                (0.95, 0.98, 0.99),
                (0.5, 0.7, 0.9),
                (0.25, 0.4),
                (0.5, 0.8, 1.2),
                (0.15, 0.3, 0.5),
                (-6, 0, 6, 12),
            )
            policies = (dict(zip(params, vals)) for vals in combinations)
        else:
            policies = (
                {**p, "attack": attack}
                for p in physical_grid("vibrato")
                for attack in (-6, 0, 3, 6, 12)
            )
        for p in policies:
            predictions = {}
            for k, f in mats.items():
                if kind == "bend":
                    high = f["rise"] + f["initial"]
                    amount = np.round(high)
                    predictions[k] = (
                        (abs(f["initial"]) <= p["anchor"])
                        & (f["periodicity"] >= p["periodicity"])
                        & (f["rise"] >= p["rise"])
                        & (amount >= 1)
                        & (amount <= 2)
                        & (abs(high - amount) <= p["target_error"])
                        & (f["attack"] >= p["attack"])
                        & (
                            (abs(high - f["return"]) <= p["return_error"])
                            | ((f["apex_time"] >= p["slow"]) & (f["return"] <= 0.25))
                        )
                    )
                else:
                    predictions[k] = policy_scores(f, kind, p) & (f["attack"] >= p["attack"])
            stats = {k: metrics(d, predictions[k]) for k, d in cohorts.items()}
            rank = [min(v["f1"] for v in stats.values()), sum(v["f1"] for v in stats.values())]
            entry = {"policy": p, "rank": rank, "metrics": stats}
            if rank > unconstrained["rank"]:
                unconstrained = entry
            minimum = 0.95 if kind == "vibrato" else 0.90
            if (
                (kind != "vibrato" or p["cycles"] >= 3)
                and all(v["precision"] >= minimum for v in stats.values())
                and rank > best["rank"]
            ):
                best = entry
        result[kind] = {"selected": best, "unconstrained": unconstrained}
    output.write_text(json.dumps(result, indent=2) + "\n")


def bend_timing_tune(root: Path, output: Path) -> None:
    names = ("tune-idmt", "tune-p1-di", "tune-p1-amp")
    items = {n: load(root / ("timing-" + n)) for n in names}
    oslo = load(root / "timing-tune-oslo")
    cohorts = {n: table(items[n], "bend", 0.05 if n == "tune-idmt" else 0.1) for n in names}
    mats = {k: matrix(d) for k, d in cohorts.items()}
    mats["oslo"] = {
        f: np.array([r["values"][f] for i in oslo for r in i["motion"]]) for f in FEATURES
    }
    for name, cohort in {**items, "oslo": oslo}.items():
        for feature in ("rise_time", "crossing"):
            mats[name][feature] = np.array(
                [r["values"].get(feature, 0.0) for i in cohort for r in i["motion"]]
            )
    refs = []
    start = 0
    for i in oslo:
        for a, b in protocol_windows(i, "bend"):
            refs.append(
                np.array(
                    [start + j for j, r in enumerate(i["motion"]) if a <= r["note"]["start"] < b],
                    dtype=int,
                )
            )
        start += len(i["motion"])
    seconds = sum(i["seconds"] for i in oslo)
    best: Record = {"rank": [-1, -1]}
    unconstrained: Record = {"rank": [-1, -1]}
    params = (
        "anchor",
        "periodicity",
        "rise",
        "target_error",
        "slow",
        "crossing",
        "return_error",
        "attack",
    )
    for vals in itertools.product(
        (0.2, 0.35, 0.55),
        (0.97, 0.99),
        (0.5, 0.7, 0.9),
        (0.25, 0.4),
        (0.12, 0.22, 0.35, 0.5),
        (0.025, 0.05, 0.08),
        (0.25, 0.5),
        (0, 6),
    ):
        p = dict(zip(params, vals))
        stats = {}
        for k, f in mats.items():
            high = f["initial"] + f["rise"]
            amount = np.round(high)
            keep = (
                (abs(f["initial"]) <= p["anchor"])
                & (f["periodicity"] >= p["periodicity"])
                & (f["rise"] >= p["rise"])
                & (amount >= 1)
                & (amount <= 2)
                & (abs(high - amount) <= p["target_error"])
                & (f["attack"] >= p["attack"])
                & (f["crossing"] >= p["crossing"])
                & (
                    (abs(high - f["return"]) <= p["return_error"])
                    | ((f["rise_time"] >= p["slow"]) & (f["return"] <= 0.25))
                )
            )
            if k == "oslo":
                tp = sum(bool(np.any(keep[r])) for r in refs)
                stats[k] = summarize(
                    [
                        {
                            "tp": tp,
                            "fp": int(np.sum(keep)) - tp,
                            "fn": len(refs) - tp,
                            "seconds": seconds,
                        }
                    ]
                )
            else:
                stats[k] = metrics(cohorts[k], keep)
        rank = [min(v["f1"] for v in stats.values()), sum(v["f1"] for v in stats.values())]
        entry = {"policy": p, "rank": rank, "metrics": stats}
        if rank > unconstrained["rank"]:
            unconstrained = entry
        if all(v["precision"] >= 0.90 for v in stats.values()) and rank > best["rank"]:
            best = entry
    output.write_text(
        json.dumps({"selected": best, "unconstrained": unconstrained}, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--bend-timing", action="store_true")
    args = parser.parse_args()
    (bend_timing_tune if args.bend_timing else extended_tune if args.extended else tune)(
        args.root, args.output
    )
