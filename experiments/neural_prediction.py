"""Compare dry-input transfer predictors using frozen Neural DSP knob receipts."""

import json
import math
import statistics
import sys
from pathlib import Path

from common import file_hash, fingerprint

ROOT = Path(__file__).resolve().parents[1]
RECEIPTS = ROOT.parent / "neural-preset-lab/state/receipts"
PRESET_CUTOFF = 185
METRICS = ("active_rms_dbfs", "active_crest_db", "high_low_ratio_db")


def freeze():
    """Copy only numeric evidence, assigning all controls of each preset to one split."""
    groups = {}
    for index in range(1, PRESET_CUTOFF + 1):
        receipt = json.loads((RECEIPTS / f"{index:04}.json").read_text())
        if receipt["status"] != "complete":
            continue
        result = Path(receipt["output"]) / "knobs/evidence.json"
        data = json.loads(result.read_text())
        if data["status"] != "complete":
            continue
        key = data["job"]["preset_sha256"]
        if key in groups:
            continue
        cases = []
        for control in data["controls"].values():
            for direction in control.get("directions", {}).values():
                if direction.get("status") != "measured":
                    continue
                pred = direction["predicted_holdout_feature_changes_db"]
                for pos in ("P1", "P5"):
                    d = direction["holdouts"][pos]
                    actual = d.get("feature_changes_db", {})
                    for metric in METRICS:
                        x, y = pred.get(metric), actual.get(metric)
                        if (
                            type(x) in (int, float)
                            and type(y) in (int, float)
                            and math.isfinite(x)
                            and math.isfinite(y)
                        ):
                            cases.append([pos, metric, x, y])
        if cases:
            groups[key] = {
                "preset_sha256": key,
                "evidence_sha256": file_hash(result),
                "split": "holdout" if int(key[-4:], 16) % 4 == 0 else "development",
                "cases": cases,
            }
    destination = ROOT / "experiments/specs/neural-cory-wong-0185.json"
    with destination.open("x") as stream:
        json.dump({"groups": list(groups.values())}, stream, indent=2)
        stream.write("\n")
    print("Frozen preset groups:", len(groups))


def scales(settings, development):
    if settings["method"] == "unchanged-p3":
        return {(pos, metric): 1.0 for pos in ("P1", "P5") for metric in METRICS}
    if settings["method"] != "shrink-large-changes":
        raise ValueError("Unknown prediction method")
    bounds = [x / 20 for x in range(8, 21)]
    return {
        (pos, metric): min(
            bounds,
            key=lambda scale: sum(
                abs(row[2] * scale - row[3])
                for group in development
                for row in group["cases"]
                if row[0] == pos and row[1] == metric
            ),
        )
        for pos in ("P1", "P5")
        for metric in METRICS
    }


def evaluate(groups, factors):
    errors = {}
    for pos in ("P1", "P5"):
        aggregates = [
            [
                abs(x * factors[(pickup, metric)] - y)
                for pickup, metric, x, y in group["cases"]
                if pickup == pos
            ]
            for group in groups
        ]
        errors[pos] = statistics.mean(
            statistics.mean(values) for values in aggregates if values
        )
    return -statistics.mean(errors.values()), {
        f"negative_mae_{pos.lower()}": -v for pos, v in errors.items()
    }


def run(request_path):
    request = json.loads(Path(request_path).read_text())
    source = Path(request["input"]["path"])
    if file_hash(source) != request["input"]["sha256"]:
        raise ValueError("Evidence no longer matches the frozen request")
    if request["evaluation"][
        "evaluator_id"
    ] != "neural-heldout-preset-mae:" + file_hash(Path(__file__)):
        raise ValueError("The frozen evaluator hash does not match")
    if request["baseline"] != {"method": "unchanged-p3"}:
        raise ValueError("Future rounds must supply the exact saved scale coefficients")
    groups = json.loads(source.read_text())["groups"]
    train = [group for group in groups if group["split"] == "development"]
    holdout = [group for group in groups if group["split"] == "holdout"]
    assert (
        fingerprint([group["preset_sha256"] for group in holdout])
        == request["evaluation"]["holdout_id"]
    )
    assert len(holdout) >= 20 and len(train) >= 20
    base_score, base_metrics = evaluate(holdout, scales(request["baseline"], train))
    factors = scales(request["candidate"], train)
    candidate_score, candidate_metrics = evaluate(holdout, factors)
    preset = {
        "schema": "local-benchmark-preset/v1",
        "project": request["project"],
        "benchmark": request["benchmark"],
        "candidate": request["candidate"],
        "scales": {":".join(k): v for k, v in factors.items()},
        "holdout_groups": len(holdout),
    }
    Path("preset.json").write_text(json.dumps(preset) + "\n")
    print(
        json.dumps(
            {
                "outcome": "evaluated",
                "baseline_score": base_score,
                "candidate_score": candidate_score,
                "baseline_metrics": base_metrics,
                "candidate_metrics": candidate_metrics,
                "artifact": "preset.json",
            }
        )
    )


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze()
    else:
        run(sys.argv[1])
