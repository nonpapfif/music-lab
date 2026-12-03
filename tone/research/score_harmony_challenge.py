"""Compare the original independent harmony heads with the revised joint estimator."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from research.evaluate_vocal_fx import rows, write_json
from vocal_fx import calibrated_estimates, signal_estimates, tree_predict


def legacy_harmony(f: dict[str, float], model: dict[str, Any]) -> tuple[int, int]:
    if model["schema"] != 2:
        raise ValueError("Expected the original schema-2 model")
    x = [f[name] for name in model["features"]]
    p = {}
    for name in ("harmony_scale", "harmony_above", "harmony_abs"):
        method = model["target_methods"][name]
        if method == "signal":
            value = signal_estimates(f)[name]
        elif method == "prior":
            value = model["priors"][name]
        else:
            value = float(np.mean([tree_predict(t, x) for t in model["targets"][name]]))
        p[name] = value
    mode = int(p["harmony_scale"] >= .5)
    candidates = (2, 4) if mode else (3, 4, 7)
    interval = min(candidates, key=lambda n: abs(p["harmony_abs"] - n))
    return mode, interval if p["harmony_above"] >= .5 else -interval


def summary(items: list[dict[str, Any]], method: str) -> dict[str, Any]:
    truth = [(r["actual_mode"], r["actual_interval"]) for r in items]
    predictions = [(r[f"{method}_mode"], r[f"{method}_interval"]) for r in items]
    matched = [(a,b) for a,b in zip(truth,predictions,strict=True) if a[0] == b[0]]
    result: dict[str, Any] = {
        "n": len(items), "mode_accuracy": float(len(matched)/len(items)),
        "direction_accuracy": float(np.mean([(a[1] > 0) == (b[1] > 0)
                                            for a,b in zip(truth,predictions,strict=True)])),
        "joint_accuracy": float(np.mean([a == b for a,b in zip(truth,predictions,strict=True)])),
    }
    for mode, name in ((0, "semitones"), (1, "scale_steps")):
        errors = [abs(a[1]-b[1]) for a,b in matched if a[0] == mode]
        result[f"{name}_n"] = len(errors)
        result[f"{name}_mae"] = float(np.mean(errors)) if errors else None
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    args = parser.parse_args()
    old = json.loads((args.old / "calibration.json").read_text())
    new = json.loads((args.new / "calibration.json").read_text())
    challenge = args.new / "harmony-challenge"
    data = {
        "original-full": rows(args.new, "test"),
        "original-active": rows(args.new, "test", active=True),
        "phrase-full": rows(args.new, "phrases"),
        "phrase-active": rows(args.new, "phrases", active=True),
        "fresh-full": rows(challenge, "test"),
    }
    for base, name in ((args.new, "original"), (challenge, "fresh")):
        separated = rows(base, "test", separated=True)
        paired = {r["label"] for r in separated}
        data[f"{name}-paired"] = [r for r in rows(base, "test") if r["label"] in paired]
        data[f"{name}-separated"] = separated
    results = {}
    all_items = []
    for name, records in data.items():
        items = []
        for row in records:
            if not row["truth"]["harmony"]:
                continue
            if row["group"] in new["harmony_tuning_groups"]:
                raise ValueError(f"Harmony singer leakage: {row['group']}")
            f, t = row["features"], row["truth"]
            before = legacy_harmony(f, old)
            pred = calibrated_estimates(f, new)
            items.append({"set":name, "label":row["label"], "group":row["group"],
                          "engine":row["engine"], "actual_mode":int(t["harmony_scale"]),
                          "actual_interval":int(t["harmony_interval"]),
                          "before_mode":before[0], "before_interval":before[1],
                          "after_mode":int(pred["harmony_scale"]),
                          "after_interval":int(pred["harmony_interval"])})
        results[name] = {method: summary(items,method) for method in ("before","after")}
        all_items.extend(items)
    with (args.new / "harmony-before-after.csv").open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_items[0]))
        writer.writeheader()
        writer.writerows(all_items)
    write_json(args.new / "harmony-before-after.json", results)


if __name__ == "__main__":
    main()
