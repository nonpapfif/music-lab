"""Generate paired group-bootstrap summaries for the live transcription benchmark."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from research.chord_accuracy import write

Record = dict[str, Any]


def paired(values: list[tuple[str, float, float]]) -> Record:
    """Resample source-song groups, never individual conditions or notes."""
    by_group: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for group, base, candidate in values:
        by_group[group].append((base, candidate))
    groups = list(by_group.values())
    rng = np.random.default_rng(20261203)
    sums = np.asarray([sum(b - a for a, b in group) for group in groups])
    counts = np.asarray([len(group) for group in groups])
    indices = rng.integers(0, len(groups), (5000, len(groups)))
    sampled = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)
    base_values, candidate_values = [a for _, a, _ in values], [b for _, _, b in values]
    changes = [b - a for a, b in zip(base_values, candidate_values)]
    return {
        "items": len(values),
        "groups": len(groups),
        "baseline": statistics.mean(base_values),
        "candidate": statistics.mean(candidate_values),
        "baseline_sd": statistics.stdev(base_values) if len(base_values) > 1 else 0.0,
        "candidate_sd": statistics.stdev(candidate_values) if len(candidate_values) > 1 else 0.0,
        "delta": statistics.mean(changes),
        "interval": np.quantile(sampled, [0.025, 0.975]).tolist(),
        "wins": sum(x > 0 for x in changes),
        "losses": sum(x < 0 for x in changes),
    }


def note_results(rows: list[Record]) -> Record:
    result = {}
    for dataset, target in sorted({(r["dataset"], r["target"]) for r in rows}):
        subset = [r for r in rows if r["dataset"] == dataset and r["target"] == target]
        clean = {r.get("song", r["id"]): r for r in subset if r["condition"] == "clean"}
        conditions = {}
        for condition in sorted({r["condition"] for r in subset}):
            cohort = [r for r in subset if r["condition"] == condition]
            conditions[condition] = {
                measure: paired(
                    [
                        (r["group"], r["baseline"][measure]["f1"], r["candidate"][measure]["f1"])
                        for r in cohort
                    ]
                )
                for measure in ("onset", "offset")
            }
            conditions[condition]["triggered"] = sum(r["triggered"] for r in cohort)
            if clean:
                pairs = [
                    (
                        r["group"],
                        clean[song]["baseline"]["onset"]["f1"],
                        r["baseline"]["onset"]["f1"],
                    )
                    for r in cohort
                    if (song := r.get("song", r["id"])) in clean
                ]
                if pairs:
                    conditions[condition]["baseline_clean_loss"] = paired(pairs)
        result[f"{dataset}/{target}"] = conditions
    return result


def harmony_results(rows: list[Record]) -> Record:
    result = {}
    for dataset in sorted({r["dataset"] for r in rows}):
        cohort = [r for r in rows if r["dataset"] == dataset]
        clean = {r["id"]: r for r in cohort if r["condition"] == "clean"}
        by_condition = {}
        for condition in sorted({r["condition"] for r in cohort}):
            subset = [r for r in cohort if r["condition"] == condition and r["id"] in clean]
            scores = {}
            for name in ("majmin", "sevenths", "key"):

                def extract(r: Record, name: str = name) -> float | None:
                    return (
                        (r["key_score"]["weighted"] if r["key_score"] else None)
                        if name == "key"
                        else r["chords"][name]
                    )

                comparable = [
                    (r["group"], a, b)
                    for r in subset
                    if (a := extract(clean[r["id"]])) is not None and (b := extract(r)) is not None
                ]
                if comparable:
                    scores[name] = paired(comparable)
            by_condition[condition] = scores
        result[dataset] = by_condition
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    for filename, summarize in (
        ("test-rows.json", note_results),
        ("harmony-test.json", harmony_results),
        ("separated-test.json", note_results),
    ):
        path = args.root / filename
        if path.is_file():
            write(
                path.with_name(path.stem + "-summary.json"), summarize(json.loads(path.read_text()))
            )


if __name__ == "__main__":
    main()
