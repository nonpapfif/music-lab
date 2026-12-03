"""Compare retrieval scores on independent groups of clean, mixed and separated clips."""

import argparse
import json
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any

import numpy as np

from minifreak_lab.match_features import Audio, PhraseFeatures, distance, measure, read_wav
from minifreak_lab.match_midi import read_midi
from minifreak_lab.match_search_features import (
    SearchProfile,
    classify_sound,
    measure_search,
    search_components,
)
from minifreak_lab.matcher import _align

# Fixed before reading the held-out split. Tune on source song groups only.
METHODS = {
    "baseline": {"baseline": 1.0},
    "shared": {"baseline": 0.5, "shared": 0.5},
    "shared_pooled": {"baseline": 0.35, "shared": 0.35, "pooled": 0.3},
    "coverage": {"baseline": 0.5, "coverage": 0.5},
    "coverage_pooled": {"baseline": 0.4, "pooled": 0.3, "coverage": 0.3},
    "pooled": {"baseline": 0.5, "pooled": 0.5},
    "broad": {"baseline": 0.35, "pooled": 0.35, "broad": 0.3},
    "cepstral": {"baseline": 0.45, "pooled": 0.25, "broad": 0.15, "cepstral": 0.15},
    "dynamic": {
        "baseline": 0.35,
        "pooled": 0.25,
        "broad": 0.15,
        "cepstral": 0.1,
        "motion": 0.05,
        "envelope": 0.05,
        "width": 0.05,
    },
    "robust": {"baseline": 0.15, "pooled": 0.4, "broad": 0.3, "cepstral": 0.15},
    "dynamic_class": {
        "baseline": 0.35,
        "pooled": 0.25,
        "broad": 0.15,
        "cepstral": 0.1,
        "motion": 0.05,
        "envelope": 0.05,
        "width": 0.05,
        "class": 0.15,
    },
    "robust_class": {
        "baseline": 0.15,
        "pooled": 0.4,
        "broad": 0.3,
        "cepstral": 0.15,
        "class": 0.15,
    },
    "pool_only": {"pooled": 0.75, "broad": 0.25},
    "spectral_dynamic": {
        "pooled": 0.5,
        "broad": 0.2,
        "cepstral": 0.15,
        "motion": 0.05,
        "envelope": 0.1,
    },
}


def score(components: dict[str, float], weights: dict[str, float]) -> float:
    selected = [(value, weights[key]) for key, value in components.items() if key in weights]
    return sum(value * weight for value, weight in selected) / sum(w for _, w in selected)


def param_error(query: dict[str, Any], candidate: dict[str, Any]) -> float | None:
    edits = query["inputs"]["edits"]
    truth, candidate_values = query["settings"], candidate["settings"]
    errors = [
        abs(truth[key] - candidate_values[key])
        for key in edits
        if key in truth and key in candidate_values
    ]
    return fmean(errors) if errors else None


def mfcc(audio: Audio, rate: int) -> Audio:
    """13 non-energy MFCCs: 40 mel filters, 2048 samples, 480-sample hop."""
    n_fft = 2048
    padded = np.pad(audio, ((0, 0), (n_fft // 2, n_fft // 2)))
    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft, axis=-1)[:, ::480, :]
    power = np.square(np.abs(np.fft.rfft(frames * np.hanning(n_fft), axis=-1))).mean(0)
    frequency = np.fft.rfftfreq(n_fft, 1 / rate)
    mel = 2595 * np.log10(1 + frequency / 700)
    edges = np.linspace(0, mel[-1], 42)
    filters = np.maximum(
        0,
        np.minimum(
            (mel[None, :] - edges[:-2, None]) / (edges[1:-1, None] - edges[:-2, None]),
            (edges[2:, None] - mel[None, :]) / (edges[2:, None] - edges[1:-1, None]),
        ),
    )
    energies = power @ filters.T
    energies /= max(float(energies.max()), 1e-30)
    logmel = np.log(np.maximum(energies, 1e-8))
    dct = np.cos(np.pi / 40 * (np.arange(40) + 0.5) * np.arange(1, 14)[:, None])
    return np.asarray((logmel @ dct.T) * np.sqrt(2 / 40))


def run(root: Path, split: str, stage: str) -> list[dict[str, Any]]:
    manifest = json.loads((root / f"{split}-mix.json").read_text())
    mixture, rate = (
        read_wav(
            root / f"{split}-mix.wav" if stage == "mix" else root / f"{split}-separated/synth.wav",
            48000,
        )
        if stage != "clean"
        else (None, 48000)
    )
    groups = json.loads((root / "groups.json").read_text())
    results = []
    for group in groups:
        if group["split"] != split:
            continue
        midi = read_midi(Path(group["midi"]))
        candidates: dict[str, tuple[dict[str, Any], PhraseFeatures, SearchProfile]] = {}
        mfccs = {}
        count = None
        for row in group["factory"]:
            audio, _ = read_wav(Path(row["entry"]["entry"]).parent / "raw.wav")
            count = audio.shape[1] if count is None else count
            features = measure(_align(audio, count), rate, midi.note_spans)
            candidates[row["key"]] = row, features, measure_search(features)
            mfccs[row["key"]] = mfcc(_align(audio, count), rate)
        if count is None:
            continue
        edits = {row["key"]: row for row in group["edits"]}
        entries = {row["key"]: row["entry"] for row in [*group["factory"], *group["edits"]]}
        queries = (
            [
                {
                    "key": r["key"],
                    "target": r["target"],
                    "source_wav": str(Path(r["entry"]["entry"]).parent / "raw.wav"),
                }
                for r in edits.values()
            ]
            if stage == "clean"
            else [r for r in manifest["segments"] if r["group"] == group["name"]]
        )
        for query in queries:
            key, target = query["key"], query["target"]
            audio = (
                read_wav(Path(query["source_wav"]))[0]
                if mixture is None
                else mixture[:, query["offset"] : query["offset"] + query["count"]]
            )
            reference = measure(_align(audio, count), rate, midi.note_spans)
            if reference.status != "ok":
                print("Silent", group["name"], key, flush=True)
                continue
            profile = measure_search(reference)
            distances = {
                candidate_key: search_components(reference, f, profile, p)
                for candidate_key, (row, f, p) in candidates.items()
            }
            labels = {k: row[0]["label"] for k, row in candidates.items()}
            class_scores = classify_sound(distances, labels)
            class_prediction = min(class_scores, key=lambda category: class_scores[category])
            for candidate_key, v in distances.items():
                v["class"] = class_scores[labels[candidate_key]]
            clean = _align(read_wav(Path(query["source_wav"]))[0], count)
            clean_features = measure(clean, rate, midi.note_spans)
            clean_mfcc = mfcc(clean, rate)
            truth = candidates[target][0]
            for method, weights in METHODS.items():
                ranked = sorted(
                    distances, key=lambda candidate: score(distances[candidate], weights)
                )
                closest = candidates[ranked[0]][0]
                clean_candidate = candidates[ranked[0]][1]
                clean_distance = distance(clean_features, clean_candidate)
                results.append(
                    {
                        "group": group["name"],
                        "key": key,
                        "target": target,
                        "stage": stage,
                        "target_name": truth["name"],
                        "target_label": truth["label"],
                        "class_prediction": class_prediction,
                        "clean_spectral_distance": clean_distance["components"]["spectrum"],
                        "clean_mfcc_l1": float(np.mean(np.abs(clean_mfcc - mfccs[ranked[0]]))),
                        "method": method,
                        "rank": ranked.index(target) + 1,
                        "selected_name": closest["name"],
                        "selected_label": closest["label"],
                        "parameter_mae": param_error(entries[key], closest["entry"]),
                        "selected_baseline_distance": distances[ranked[0]]["baseline"],
                        "selected_cepstral_distance": distances[ranked[0]]["cepstral"],
                        "target_distance": score(distances[target], weights),
                        "ranked_keys": ranked,
                    }
                )
        print(split, stage, group["name"], len(queries), flush=True)
    return results


def summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        method: {
            "n": len(items),
            "top1": fmean(r["rank"] == 1 for r in items),
            "top5": fmean(r["rank"] <= 5 for r in items),
            "mean_rank": fmean(r["rank"] for r in items),
            "rank_sd": pstdev(r["rank"] for r in items),
            "clean_spectral_distance": fmean(r["clean_spectral_distance"] for r in items),
            "clean_mfcc_l1": fmean(r["clean_mfcc_l1"] for r in items),
            "classifier": fmean(r["class_prediction"] == r["target_label"] for r in items),
            "category": fmean(r["selected_label"] == r["target_label"] for r in items),
            "parameter_mae": fmean(errors)
            if (errors := [r["parameter_mae"] for r in items if r["parameter_mae"] is not None])
            else None,
            "baseline_distance": fmean(r["selected_baseline_distance"] for r in items),
            "cepstral_distance": fmean(r["selected_cepstral_distance"] for r in items),
        }
        for method in METHODS
        if (items := [r for r in results if r["method"] == method])
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--split", required=True, choices=["tune", "test"])
    parser.add_argument("--stage", required=True, choices=["clean", "mix", "separated"])
    args = parser.parse_args()
    records = run(args.root, args.split, args.stage)
    result = {"summary": summary(records), "records": records}
    target = args.root / f"{args.split}-{args.stage}-results.json"
    target.write_text(json.dumps(result, indent=2))
    print(json.dumps(result["summary"], indent=2))
