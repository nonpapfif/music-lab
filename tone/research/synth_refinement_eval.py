"""Replay candidate selection on existing verified edit renders without using the target bytes."""

import argparse
import json
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any

from minifreak_lab.match_features import measure, read_wav
from minifreak_lab.match_midi import read_midi
from minifreak_lab.match_search_features import measure_search, search_components
from minifreak_lab.matcher import _align
from research.synth_rank_eval import METHODS, param_error, score


def evaluate(root: Path, split: str, selected: str) -> dict[str, Any]:
    """Compare both scores over identical coarse preset and fine candidate libraries.

    Query states and exact requested-edit duplicates are excluded. This tests
    ranking, not the adaptive trial-generation behavior of the live matcher.
    """
    records = []
    groups = json.loads((root / "groups.json").read_text())
    for group in groups:
        if group["split"] != split or not group["edits"]:
            continue
        phrase = read_midi(Path(group["midi"]))
        factory = {r["key"]: r for r in group["factory"]}
        entries = {r["key"]: r["entry"] for r in [*group["factory"], *group["edits"]]}
        parent = {r["key"]: r["target"] for r in group["edits"]}
        features = {}
        profiles = {}
        count = None
        for key, entry in entries.items():
            audio, rate = read_wav(Path(entry["entry"]).parent / "raw.wav")
            count = audio.shape[1] if count is None else count
            feature = measure(_align(audio, count), rate, phrase.note_spans)
            features[key] = feature
            profiles[key] = measure_search(feature)
        for key, target in parent.items():
            query = entries[key]
            alternatives = {
                option: search_components(features[key], feature, profiles[key], profiles[option])
                for option, feature in features.items()
                if option in factory
                or (
                    option != key
                    and entries[option]["settings"] != query["settings"]
                    and entries[option]["inputs"]["edits"] != query["inputs"]["edits"]
                )
            }
            for method in ("baseline", selected):
                weights = METHODS[method]
                ranked = sorted(factory, key=lambda option: score(alternatives[option], weights))
                seed = ranked[0]
                eligible = {
                    option: v
                    for option, v in alternatives.items()
                    if option == seed or parent.get(option) == seed
                }
                best = min(eligible, key=lambda option: score(eligible[option], weights))
                records.append(
                    {
                        "group": group["name"],
                        "query": key,
                        "source": target,
                        "method": method,
                        "selected": best,
                        "seed": seed,
                        "seed_mae": param_error(query, entries[seed]),
                        "refined_mae": param_error(query, entries[best]),
                        "target_distance": alternatives[best]["baseline"],
                    }
                )
        print(split, group["name"], len(parent), flush=True)
    summary = {}
    for method in ("baseline", selected):
        rows = [r for r in records if r["method"] == method]
        errors = [r["refined_mae"] for r in rows if r["refined_mae"] is not None]
        summary[method] = {
            "n": len(rows),
            "seed_mae": fmean(r["seed_mae"] for r in rows if r["seed_mae"] is not None),
            "refined_mae": fmean(errors),
            "refined_mae_sd": pstdev(errors),
            "baseline_distance": fmean(r["target_distance"] for r in rows),
        }
    return {"summary": summary, "records": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--split", required=True, choices=["tune", "test"])
    parser.add_argument("--method", required=True, choices=METHODS)
    args = parser.parse_args()
    result = evaluate(args.root, args.split, args.method)
    path = args.root / f"{args.split}-refinement-{args.method}.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result["summary"], indent=2))
