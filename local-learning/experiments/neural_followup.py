"""Seal a second Neural transfer experiment when independent measurements exist."""

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import file_hash, fingerprint, load
from neural_prediction import METRICS, RECEIPTS, evaluate

from learning import atomic_write, read_ledger

FIRST = ROOT / "experiments/specs/neural-cory-wong-0185.json"
REQUEST = ROOT / "experiments/requests/neural-r2.json"
PACK = ROOT / "experiments/specs/neural-followup.json"
STREAM = "quad-cortex-tone/neural-pickup-transfer"
MIN_GROUPS = 24
PLUGIN = "Archetype Cory Wong X"
POSITIONS = ("P1", "P5")


def measure_groups(evidence):
    cases = []
    for control in evidence["controls"].values():
        for direction in control.get("directions", {}).values():
            if direction.get("status") != "measured":
                continue
            values = direction["predicted_holdout_feature_changes_db"]
            for pos in POSITIONS:
                actual = direction["holdouts"][pos].get("feature_changes_db", {})
                for metric in METRICS:
                    x, y = values.get(metric), actual.get(metric)
                    if all(type(value) in (float, int) and math.isfinite(value) for value in (x, y)):
                        cases.append([pos, metric, x, y])
    return cases


def verified_factors(preset):
    return {tuple(key.split(":", 1)): value for key, value in preset["scales"].items()}


def shrink_at_large_delta(groups, scales, cap):
    return [
        {
            **group,
            "cases": [
                [pos, metric, math.copysign(min(abs(x * scales[(pos, metric)]), cap), x), y]
                for pos, metric, x, y in group["cases"]
            ],
        }
        for group in groups
    ]


def candidate_evaluation(groups, scales, cap):
    units = {(pos, metric): 1.0 for pos in POSITIONS for metric in METRICS}
    return evaluate(shrink_at_large_delta(groups, scales, cap), units)


def evaluator_id():
    paths = (Path(__file__), Path(__file__).with_name("neural_prediction.py"))
    return "neural-large-delta-clip:" + fingerprint([file_hash(path) for path in paths])


def plan(state):
    if REQUEST.exists():
        return
    preset_ref = read_ledger(state)["active_presets"].get(STREAM)
    if not preset_ref or preset_ref["candidate"] != {"method": "shrink-large-changes"}:
        return
    preset_path = Path(preset_ref["artifact"])
    if file_hash(preset_path) != preset_ref["sha256"]:
        raise ValueError("The accepted Neural comparator does not match its saved digest")
    development_key = fingerprint([preset_ref["sha256"], file_hash(FIRST), evaluator_id()])
    note_path = state / "neural-plan.json"
    cached = load(note_path) if note_path.exists() else {}
    if (
        cached.get("development_key") == development_key
        and cached.get("reason") == "large_delta_clip_no_development_gain"
    ):
        return
    first = load(FIRST)["groups"]
    old = {group["preset_sha256"] for group in first}
    development = [group for group in first if group["split"] == "development"]
    scales = verified_factors(load(preset_path))
    baseline, metrics = evaluate(development, scales)
    trials = []
    for cap in (0.75, 1.5, 3.0, 6.0):
        score, guards = candidate_evaluation(development, scales, cap)
        if score - baseline >= 0.01 and all(guards[name] >= value for name, value in metrics.items()):
            trials.append((score, cap))
    note = {
        "project": "quad-cortex-tone",
        "benchmark": "neural-pickup-transfer",
        "development_key": development_key,
    }
    if not trials:
        note["reason"] = "large_delta_clip_no_development_gain"
    else:
        fresh = []
        for path in sorted(RECEIPTS.glob("[0-9][0-9][0-9][0-9].json")):
            if int(path.stem) <= 185:
                continue
            receipt = load(path)
            if receipt.get("status") != "complete" or receipt.get("plugin") != PLUGIN:
                continue
            evidence = load(Path(receipt["output"]) / "knobs/evidence.json")
            key = evidence["job"]["preset_sha256"]
            if evidence["status"] != "complete" or key in old:
                continue
            cases = measure_groups(evidence)
            if cases:
                old.add(key)
                fresh.append({"preset_sha256": key, "cases": cases})
            if len(fresh) >= MIN_GROUPS:
                break
        note.update(reason="waiting_for_fresh_neural_presets", collected=len(fresh), total=MIN_GROUPS)
        if len(fresh) >= MIN_GROUPS:
            cap = max(trials)[1]
            atomic_write(PACK, {
                "groups": fresh,
                "scales": load(preset_path)["scales"],
                "baseline_sha256": preset_ref["sha256"],
            })
            atomic_write(REQUEST, {
                "id": "neural-cory-wong-transfer-r2",
                "project": note["project"],
                "benchmark": note["benchmark"],
                "baseline": preset_ref["candidate"],
                "candidate": {"method": "clip-large-deltas", "cap_db": cap},
                "input": {"path": str(PACK), "sha256": file_hash(PACK)},
                "evaluation": {
                    "evaluator_id": evaluator_id(),
                    "holdout_id": fingerprint(sorted(group["preset_sha256"] for group in fresh)),
                    "min_gain": 0.01,
                    "holdout_groups": sorted(group["preset_sha256"] for group in fresh),
                    "development_groups": sorted(group["preset_sha256"] for group in development),
                    "no_regression": sorted(metrics),
                },
                "command": [sys.executable, str(Path(__file__).resolve())],
                "timeout_seconds": 60,
                "preset_kind": "benchmark",
            })
            note["reason"] = "new_neural_holdout_admitted"
    if note != cached:
        atomic_write(note_path, note)


def run(path):
    request = load(Path(path))
    pack_path = Path(request["input"]["path"])
    if file_hash(pack_path) != request["input"]["sha256"]:
        raise ValueError("The Neural holdout digest does not match")
    pack = load(pack_path)
    groups = pack["groups"]
    keys = sorted(group["preset_sha256"] for group in groups)
    if len(set(keys)) < MIN_GROUPS or len(keys) != len(set(keys)):
        raise ValueError("The study requires independent fresh preset groups")
    config = request["evaluation"]
    if (
        config["evaluator_id"] != evaluator_id() or config["holdout_id"] != fingerprint(keys)
        or config["holdout_groups"] != keys
    ):
        raise ValueError("The Neural follow-up evaluator or holdout digest does not match")
    scales = verified_factors(pack)
    cap = request["candidate"]["cap_db"]
    baseline_score, baseline_metrics = evaluate(groups, scales)
    candidate_score, candidate_metrics = candidate_evaluation(groups, scales, cap)
    Path("preset.json").write_text(json.dumps({
        "schema": "local-benchmark-preset/v1",
        "project": request["project"],
        "benchmark": request["benchmark"],
        "candidate": request["candidate"],
        "scales": pack["scales"],
        "holdout_groups": len(groups),
    }) + "\n")
    print(json.dumps({
        "outcome": "evaluated",
        "baseline_score": baseline_score,
        "candidate_score": candidate_score,
        "baseline_metrics": baseline_metrics,
        "candidate_metrics": candidate_metrics,
        "artifact": "preset.json",
    }))


if __name__ == "__main__":
    run(sys.argv[1])
