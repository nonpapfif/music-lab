"""Development-only positive TAB and note-merge probes; never a final pass criterion."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from acoustic.guitar_event_model import CLASSES, load_model
from research.guitar_event_score import item_eval
from research.guitar_event_train import items
from research.guitar_technique import pairs, summarize

Record = dict[str, Any]


def subtype_summary(rows: list[Record], threshold: str) -> Record:
    output: Record = {}
    for kind in ("bend", "slide"):
        cohort = [r for r in rows if r["kind"] == kind and "synthetic" in r["cohort"]]
        total = matched = exact = 0
        for row in cohort:
            refs = [
                n for n in row["reference"] if kind in n["kinds"] and n.get("exact") != "bend_pre"
            ]
            predictions = row["thresholds"][threshold]["written"]
            total += len(refs)
            for i, j in pairs(refs, predictions, 0.05):
                matched += 1
                ref = refs[i]["exact"]
                mark = predictions[j]["label"]
                if kind == "bend":
                    expected = ("Bend 1/2" if ref == "bend_half" else "Bend full") + (
                        " + release" if ref == "bend_release" else ""
                    )
                    exact += int(mark == expected)
                else:
                    exact += int(mark.startswith("Slide up" if ref == "slide_up" else "Slide down"))
        output[kind] = {"references": total, "matched": matched, "correct_subtype": exact}
    idmt = [r for r in rows if r["kind"] == "bend" and "idmt" in r["cohort"]]
    output["idmt_bend_note_f1"] = {
        rule: {
            "baseline": summarize([r["baseline_" + rule] for r in idmt])["f1"],
            "merged": summarize([r["thresholds"][threshold][rule] for r in idmt])["f1"],
        }
        for rule in ("note_onset", "note_interval")
    }
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("features", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    model = load_model(args.model)
    profile = json.loads((Path(__file__).parents[1] / "profiles/band-live.json").read_text())
    jobs: list[tuple[Record, Record, Record, str]] = []
    for row in items(args.features):
        if row["cohort"] not in (
            "tune-idmt",
            "test-idmt-fs",
            "test-idmt-lp",
            "test-synthetic",
            "synthetic-varied",
        ):
            continue
        kinds = {k for n in row["reference"] for k in n["kinds"]} & set(CLASSES)
        jobs.extend((row, model, profile, k) for k in sorted(kinds))
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        future_map = {pool.submit(item_eval, job): job for job in jobs}
        for f in as_completed(future_map):
            row = f.result()
            item, _, _, kind = future_map[f]
            rows.append({**row, "kind": kind, "reference": item["reference"]})
            if len(rows) % 10 == 0:
                print(len(rows), len(jobs), flush=True)
    (args.output / "per-item.json").write_text(json.dumps(rows, indent=2))
    (args.output / "subtypes.json").write_text(
        json.dumps(
            {str(t): subtype_summary(rows, str(t)) for t in (0.15, 0.35, 0.6, 0.8)}, indent=2
        )
    )


if __name__ == "__main__":
    main()
