"""Score a blinded agy vocal-FX listening batch against its controlled-render labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from research.evaluate_vocal_fx import write_json
from vocal_fx import EFFECTS, SCHEMA, calibrated_estimates, signal_estimates


def tool_receipt(root: Path, ids: set[str]) -> tuple[list[dict[str, Any]], float]:
    events = [json.loads(line) for line in (root / "agy-listening-events.jsonl").read_text()
              .splitlines()]
    tools = [r["step_update"] for r in events if r.get("step_update", {}).get("tool_name")]
    if {t["tool_name"] for t in tools} != {"read_file"}:
        raise ValueError("Listening used a tool other than read_file")
    paths = {Path(t["tool_info"]["parameters"]["Path"]).resolve() for t in tools
             if t["state"] == "DONE"}
    required = {(root / "agy-sample" / f"{identifier}.wav").resolve() for identifier in ids}
    if paths != required:
        raise ValueError("Listening paths do not match the blinded sample")
    response = next(r["result"] for r in events if r["event"] == "result")
    if response["status"] != "SUCCESS":
        raise ValueError(f"Listening did not finish: {response['status']}")
    content = str(response["response"]).strip()
    if content.startswith("```") and content.endswith("```"):
        content = content[content.index("\n") + 1:-3].strip()
    parsed = json.loads(content)
    if not isinstance(parsed, list) or {p["id"] for p in parsed} != ids or len(parsed) != len(ids):
        raise ValueError("Listening did not return every unique sample")
    return parsed, float(response["duration_seconds"])


def presence_summary(items: list[dict[str, Any]], method: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    total_tp = total_fp = total_fn = total_known = total_correct = 0
    for effect in EFFECTS:
        truth = np.array([row["truth"][effect] >= .5 for row in items])
        guesses = [row[method].get(effect) for row in items]
        if any(x is not None and not isinstance(x, bool) for x in guesses):
            raise ValueError(f"Expected boolean or null for {method}/{effect}")
        known = np.array([x is not None for x in guesses])
        positive = np.array([x is True for x in guesses])
        tp = int(np.sum(truth & positive))
        fp = int(np.sum(~truth & positive))
        fn = int(np.sum(truth & ~positive))
        correct = int(np.sum(known & (truth == positive)))
        result[effect] = {
            "n": len(items), "answered": int(known.sum()), "correct": correct,
            "tp": tp, "fp": fp, "fn": fn, "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        }
        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_known += int(known.sum())
        total_correct += correct
    result["macro_f1"] = float(np.mean([result[e]["f1"] for e in EFFECTS]))
    result["micro_f1"] = 2 * total_tp / max(1, 2 * total_tp + total_fp + total_fn)
    result["accuracy_including_abstentions"] = total_correct / (len(items) * len(EFFECTS))
    result["answered"] = total_known
    result["total"] = len(items) * len(EFFECTS)
    return result


def score(root: Path) -> None:
    manifest = json.loads((root / "agy-sample-manifest.json").read_text())
    predictions, seconds = tool_receipt(root, set(manifest))
    model = json.loads((root / "calibration.json").read_text())
    items = []
    for answer in predictions:
        label = Path(manifest[answer["id"]])
        path = root / f"features-v{SCHEMA}" / label.relative_to(root / "renders")
        row = json.loads(path.read_text())
        if row["split"] != "test" or row["group"] in model["tuning_groups"]:
            raise ValueError("Blinded listening must use held-out singers")
        f = row["features"]
        dsp = signal_estimates(f)
        calibrated = calibrated_estimates(f, model)
        items.append({
            "id": answer["id"], "label": str(label), "truth": row["truth"],
            "agy": {e: answer.get(e) for e in EFFECTS},
            "signal": {e: bool(dsp[e] >= .5) for e in EFFECTS},
            "calibrated": {e: bool(calibrated[e] >= model["thresholds"][e]) for e in EFFECTS},
            "agy_parameters": answer, "calibrated_parameters": calibrated,
            "signal_parameters": dsp,
        })
    numerical: dict[str, Any] = {}
    for target in ("reverb_rt60", "reverb_pre_ms", "delay_ms", "delay_ping",
                   "harmony_above", "harmony_interval_semitones"):
        actual_key = "harmony_interval" if target == "harmony_interval_semitones" else target
        labelled = [r for r in items if actual_key in r["truth"]
                    and (target != "harmony_interval_semitones" or not r["truth"]["harmony_scale"])]
        answered = [r for r in labelled
                    if isinstance(r["agy_parameters"].get(target), (int, float))]
        numerical[target] = {"labelled": len(labelled), "answered": len(answered)}
        if answered:
            actual = np.array([r["truth"][actual_key] for r in answered])
            agy = np.array([r["agy_parameters"][target] for r in answered])
            numerical[target]["agy_mae"] = float(np.mean(abs(actual - agy)))
            comparable = [r for r in answered if target != "harmony_interval_semitones"
                          or r["calibrated_parameters"]["harmony_scale"] < .5]
            if comparable:
                errors = []
                for row in comparable:
                    predicted = row["calibrated_parameters"][actual_key]
                    if target in ("delay_ping", "harmony_above"):
                        predicted = float(predicted >= .5)
                    errors.append(abs(row["truth"][actual_key] - predicted))
                numerical[target]["calibrated_mae_same_answers"] = float(np.mean(errors))
                numerical[target]["calibrated_comparable"] = len(comparable)
    write_json(root / "agy-scored.json", {
        "model": "gemini-4-neon-high", "read_file_only": True, "seconds": seconds,
        "items": items, "numerical": numerical,
        "presence": {m: presence_summary(items, m) for m in ("agy", "signal", "calibrated")},
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    score(args.root)


if __name__ == "__main__":
    main()
