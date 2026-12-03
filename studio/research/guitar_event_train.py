"""Grouped development-only classifier selection and reproducible numpy export."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier  # type: ignore[import-untyped]
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]
from sklearn.metrics import average_precision_score  # type: ignore[import-untyped]
from sklearn.model_selection import StratifiedGroupKFold  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]

from acoustic.guitar_event_model import CLASSES, EVENT_METHOD, probabilities
from acoustic.guitar_events import FEATURES
from research.guitar_legato_eval import protocol_windows
from research.guitar_technique import pairs

Record = dict[str, Any]


def items(folder: Path) -> list[Record]:
    return [json.loads(p.read_text()) for p in sorted(folder.glob("*/*.json"))]


def group(item: Record) -> str:
    name = item["id"]
    if name.startswith(("AR_", "FS_", "LP_")):
        return "idmt:" + name.split("_", 1)[1]
    if "p1-" in item["cohort"]:
        return "p1:" + name
    if item["cohort"] in ("test-synthetic", "synthetic-varied"):
        return item["cohort"]
    return item.get("player", item["cohort"] + ":" + name)


def labels(item: Record, kind: str) -> set[int]:
    rows = item["events"]
    if "beats" in item:
        # Protocol windows are weak labels, never exact onsets. Train only one
        # physically plausible anchor per window.
        result = set()
        for a, b in protocol_windows(item, kind):
            possible = []
            for j, r in enumerate(rows):
                n, f = r["note"], dict(zip(FEATURES, r["values"]))
                if a <= n["start"] < b and (
                    kind == "bend"
                    and n["pitch"] == 59
                    and 0.5 <= f["target"] <= 1.5
                    or kind == "hammer_on"
                    and n["pitch"] in (59, 60)
                    and f["target_decoded"]
                    and 0.5 <= f["target"] <= 1.5
                ):
                    possible.append(j)
            if possible:
                result.add(possible[0])
        return result
    refs = [r for r in item.get("reference", []) if kind in r["kinds"]]
    # For hammer-on the label is the destination, while the event anchor is the source.
    estimated = [r["target"] or r["note"] if kind == "hammer_on" else r["note"] for r in rows]
    return {j for _, j in pairs(refs, estimated, 0.1 if "p1-" in item["cohort"] else 0.05)}


def fit(x: Any, y: Any, family: str) -> tuple[Any, Any]:
    if family == "boosted":
        model = GradientBoostingClassifier(max_depth=3, n_estimators=100, random_state=20261204)
        model.fit(x, y)
        return model, None
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=0.3, max_iter=1500, random_state=20261204)
    model.fit(scaler.transform(x), y)
    return model, scaler


def export(model: Any, scaler: Any, family: str) -> Record:
    if family == "logistic":
        return {
            "family": family,
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
            "coef": model.coef_[0].tolist(),
            "intercept": float(model.intercept_[0]),
        }
    return {
        "family": family,
        "learning_rate": model.learning_rate,
        "initial": float(np.log(model.init_.class_prior_[1] / model.init_.class_prior_[0])),
        "trees": [
            {
                k: v.tolist()
                for k, v in {
                    "feature": tree.tree_.feature,
                    "threshold": tree.tree_.threshold,
                    "left": tree.tree_.children_left,
                    "right": tree.tree_.children_right,
                    "value": tree.tree_.value[:, 0, 0],
                }.items()
            }
            for tree in model.estimators_[:, 0]
        ],
    }


def train(folder: Path, output: Path) -> None:
    data = items(folder)
    x = np.array([r["values"] for item in data for r in item["events"]])
    groups = np.array([group(item) for item in data for _ in item["events"]])
    result: Record = {
        "method": EVENT_METHOD,
        "features": FEATURES,
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "data_hashes": {item["cohort"] + "/" + item["id"]: item["audio_sha256"] for item in data},
        "inventory_sha256": hashlib.sha256((folder / "inventory.json").read_bytes()).hexdigest(),
        "classes": {},
    }
    output.mkdir(parents=True, exist_ok=True)
    for kind in CLASSES:
        truths = [labels(item, kind) for item in data]
        y = np.array(
            [
                int(j in truth)
                for item, truth in zip(data, truths)
                for j in range(len(item["events"]))
            ]
        )
        if len(set(groups[y == 1])) < 2:
            result["classes"][kind] = {"error": "Insufficient positive groups"}
            continue
        cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=20261204)
        scores: Record = {}
        for family in ("logistic", "boosted"):
            predictions = np.zeros(len(y))
            for tr, va in cv.split(x, y, groups):
                if len(set(y[tr])) < 2:
                    raise ValueError(f"No positive training data for {kind}")
                model, scaler = fit(x[tr], y[tr], family)
                predictions[va] = model.predict_proba(scaler.transform(x[va]) if scaler else x[va])[
                    :, 1
                ]
            scores[family] = float(average_precision_score(y, predictions))
        family = max(scores, key=lambda name: float(scores[name]))
        model, scaler = fit(x, y, family)
        portable = export(model, scaler, family)
        reference = model.predict_proba(scaler.transform(x) if scaler else x)[:, 1]
        error = float(np.max(abs(probabilities(portable, x) - reference)))
        if error > 1e-9:
            raise ValueError(f"Inference parity failed: {error}")
        result["classes"][kind] = {
            "cv_average_precision": scores,
            "positives": int(y.sum()),
            "events": len(y),
            "parity_max_error": error,
            **portable,
        }
        np.savez_compressed(output / f"{kind}-parity.npz", values=x, scores=reference, labels=y)
        print(kind, family, scores, int(y.sum()), len(y), flush=True)
    (output / "model.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("features", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    train(args.features, args.output)
