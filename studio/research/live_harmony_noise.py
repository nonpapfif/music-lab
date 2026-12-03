"""Evaluate chord/key spectral evidence after noise suppression on the fixed Studio grid."""

from __future__ import annotations

import argparse
import copy
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np

from acoustic.chord_estimation import HarmonyAudio, apply_spectral_harmony
from acoustic.features import Audio
from acoustic.harmony_map import apply_harmony_map
from acoustic.key_estimation import estimate_key
from acoustic.media import decode
from research.chord_accuracy import adjusted_reference, markings, metrics, write
from research.key_accuracy import score as key_score
from research.live_transcription import filtered_waveform, noise_features, spectral_components
from research.live_transcription_harmony import key_label, reference_chords
from research.live_transcription_summary import paired

Record = dict[str, Any]
METHODS = ("floor", "harmonic", "late", "floor-late")


def chord_metrics(source: Record, item: Record, x: Audio, ref: list[list[Any]]) -> Record:
    candidate = copy.deepcopy(source)
    apply_harmony_map(candidate)
    evidence = HarmonyAudio(x)
    if item["dataset"] == "guitarset":
        evidence.add("guitar", x)
    apply_spectral_harmony(candidate, evidence)
    return metrics(ref, markings(candidate))


def measure(root: Path, split: str, selection: Record | None = None) -> list[Record]:
    items = {r["id"]: r for r in json.loads((root / "manifest.json").read_text())}
    results = []
    for row in json.loads((root / f"{split}-manifest.json").read_text()):
        if row["target"] != "guitar" or row["condition"] not in ("clean", "crowd", "live"):
            continue
        item = items[row["song"]]
        destination = root / "harmony-noise" / split / item["id"] / (row["condition"] + ".json")
        if destination.exists():
            results.append(json.loads(destination.read_text()))
            continue
        source = json.loads(
            (root / "harmony" / item["id"] / row["condition"] / "studio/source.json").read_text()
        )
        x = decode(Path(row["mix"]))
        spec, power, local, floor = spectral_components(x)
        features = noise_features(power, local, floor)
        reference = adjusted_reference(reference_chords(item), source["duration_seconds"])
        baseline = metrics(reference, markings(source))
        key = key_label(item["key"])
        record = {
            "id": item["id"],
            "dataset": item["dataset"],
            "group": item["group"],
            "condition": row["condition"],
            "features": features,
            "baseline": baseline,
            "baseline_key": key_score(key, source["key_candidate"]) if key else None,
            "methods": {},
        }
        methods: tuple[str, ...] = METHODS if row["condition"] != "clean" else ()
        if selection is not None:
            chosen = selection[item["dataset"]]["selected"]
            methods = (
                (chosen["method"],)
                if chosen["gain"] > 0 and features[chosen["feature"]] > chosen["cutoff"]
                else ()
            )
        for method in methods:
            wave = filtered_waveform(x, spec, power, local, floor, method)
            record["methods"][method] = {
                "chords": chord_metrics(source, item, wave, reference),
                "key": key_score(key, estimate_key(wave)) if key else None,
            }
        write(destination, record)
        results.append(record)
        print(split, item["id"], row["condition"], flush=True)
    return results


def select(rows: list[Record]) -> Record:
    selected: Record = {}
    for dataset in ("guitarset", "slakh"):
        cohort = [r for r in rows if r["dataset"] == dataset]
        clean = [r for r in cohort if r["condition"] == "clean"]
        dirty = [r for r in cohort if r["condition"] != "clean"]
        candidates: list[Record] = []
        for feature, multiplier, method in itertools.product(
            ("broadband", "floor"), (1.01, 1.15, 1.35), METHODS
        ):
            cutoff = max(r["features"][feature] for r in clean) * multiplier
            deltas = [
                r["methods"][method]["chords"][metric] - r["baseline"][metric]
                if r["features"][feature] > cutoff
                else 0.0
                for r in dirty
                for metric in ("majmin", "sevenths")
                if r["baseline"][metric] is not None
            ]
            candidates.append(
                {
                    "feature": feature,
                    "cutoff": cutoff,
                    "method": method,
                    "gain": float(np.mean(deltas)),
                }
            )
        best = max(candidates, key=lambda r: float(r["gain"]))
        selected[dataset] = {
            "selected": best,
            "candidates": candidates,
        }
    return selected


def summarize(rows: list[Record], selection: Record) -> Record:
    result = {}
    for dataset, policy in selection.items():
        chosen = policy["selected"]
        by_condition = {}
        for condition in ("clean", "crowd", "live"):
            cohort = [r for r in rows if r["dataset"] == dataset and r["condition"] == condition]
            by_metric = {}
            for metric in ("majmin", "sevenths", "key"):
                pairs = []
                for row in cohort:
                    base = (
                        row["baseline_key"]["weighted"]
                        if (metric == "key" and row["baseline_key"] is not None)
                        else row["baseline"].get(metric)
                    )
                    if base is None:
                        continue
                    candidate = base
                    if chosen["method"] in row["methods"]:
                        record = row["methods"][chosen["method"]]
                        candidate = (
                            record["key"]["weighted"]
                            if metric == "key"
                            else record["chords"][metric]
                        )
                    pairs.append((row["group"], base, candidate))
                if pairs:
                    by_metric[metric] = paired(pairs)
            by_condition[condition] = by_metric
        result[dataset] = by_condition
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("split", choices=("tune", "test"))
    args = parser.parse_args()
    folder = args.root / "harmony-noise"
    selection = (
        json.loads((folder / "selection.json").read_text()) if args.split == "test" else None
    )
    rows = measure(args.root, args.split, selection)
    write(folder / f"{args.split}-rows.json", rows)
    if args.split == "tune":
        write(folder / "selection.json", select(rows))
    else:
        assert selection is not None
        write(folder / "summary.json", summarize(rows, selection))


if __name__ == "__main__":
    main()
