"""Descriptive Bank 7 cabinet and switch-label diagnostics, with no fitting."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

import guitar_fx
from research.song_tone_settings import load, save, sha


def expected_cabs(scene: str) -> set[str]:
    names = {
        "7B": "212 US TWN C12Q 00s",
        "7C": "212 Zila Fatboy V30 '02",
        "7D": "Headroom Hero Cab",
        "7E": "412 Brit 60A G75 80s",
        "7F": "212 Rols Jazz ’87",
        "7G": "212 UK C30 GB ’69",
    }
    slot = scene.split("-")[0]
    result = {names[slot]}
    if scene == "7D-G":
        result.add("110 US PRN Gold G10")
    return result


def switches(estimate: dict[str, Any]) -> dict[str, bool]:
    return {"comp": estimate["compression"] == "on", "drive": estimate["drive"] != "none",
            "mod": estimate["modulation"] != "none", "delay": estimate["delay"] == "on",
            "reverb": estimate["reverb"] != "none"}


def score(rows: list[dict[str, Any]], prediction: str) -> dict[str, Any]:
    by_effect = {}
    for effect in ("comp", "drive", "mod", "delay", "reverb"):
        tp = sum(row["truth"][effect] and row[prediction][effect] for row in rows)
        tn = sum(not row["truth"][effect] and not row[prediction][effect] for row in rows)
        fp = sum(not row["truth"][effect] and row[prediction][effect] for row in rows)
        fn = sum(row["truth"][effect] and not row[prediction][effect] for row in rows)
        by_effect[effect] = {
            "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "balanced_accuracy": ((tp/(tp+fn)+tn/(tn+fp))/2 if tp+fn and tn+fp else None),
            "f1": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
        }
    item_accuracy = [sum(row["truth"][e] == row[prediction][e] for e in row["truth"])/5
                     for row in rows]
    balanced = [r["balanced_accuracy"] for r in by_effect.values()
                if r["balanced_accuracy"] is not None]
    return {"effects": by_effect, "mean_item_accuracy": statistics.mean(item_accuracy),
            "sd_item_accuracy": statistics.stdev(item_accuracy),
            "macro_balanced_accuracy": statistics.mean(balanced)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root
    out = root/"song-tone-settings"
    historical = root/"qc-reamp/historical-v1"
    bank = out/"bank7-evaluation.json"
    labels = root/"tone-real-targets/switch-design.json"
    model_path = root/"guitar-fx/round2/models/selected-model.json"
    document = historical/"bank7-final-master-6songs-out3-mono-2026-11-28.md"
    sources = (bank, labels, model_path, document, historical/"manifest.json")
    protocol = {"hashes": {str(p): sha(p) for p in sources},
                "window": [2., 6.], "split": "same 28 historical test-only scenes",
                "purpose": "post-hoc descriptive design-label diagnostic",
                "comparator": "signal-only rules, fitted round2 model",
                "numeric_fields": "Only same amp, mutually named bass/treble controls"}
    save(out/"bank7-diagnostics-protocol.json", protocol)
    label_rows: list[dict[str, Any]] = json.loads(labels.read_text())
    truth = {row["id"]: row["truth"] for row in label_rows}
    captures = {row["id"]: row for row in load(historical/"manifest.json")["renders"]}
    model = load(model_path)
    rows = []
    for row in load(bank)["rows"]:
        scene = row["scene"]
        capture = captures[scene]
        path = historical/capture["audio"]["path"]
        if sha(path) != capture["audio"]["sha256"]:
            raise ValueError(f"Historical capture hash mismatch: {scene}")
        base = switches(guitar_fx.analyze(path, 2., 4.)["estimates"])
        fitted = switches(guitar_fx.analyze(path, 2., 4., model)["estimates"])
        expected = expected_cabs(scene)
        blocks = row["best_amp_cab"]["blocks"]
        item = {"id": scene, "truth": truth[scene], "baseline": base, "fitted": fitted,
                "cab_truth": sorted(expected), "retrieved_cab": blocks[1]["name"],
                "cab_hit": expected == {blocks[1]["name"]},
                "baseline_cab_hit": expected.issubset(row["baseline_blocks"]),
                "amp_hit": row["retrieved_hit"]}
        if row["retrieved_hit"] and scene.startswith("7G-"):
            parameters = blocks[0]["parameters"]
            item["numeric_abs_errors"] = {
                "bass": abs(float(parameters["bass"])-5.6),
                "treble": abs(float(parameters["treble"])-4.4),
            }
        rows.append(item)
    save(out/"bank7-diagnostics.json", {
        "rows": rows, "baseline": score(rows, "baseline"), "fitted": score(rows, "fitted"),
        "cab_hits": sum(r["cab_hit"] for r in rows),
        "baseline_cab_hits": sum(r["baseline_cab_hit"] for r in rows),
        "joint_amp_cab_hits": sum(r["amp_hit"] and r["cab_hit"] for r in rows),
    })


if __name__ == "__main__":
    main()
