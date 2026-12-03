"""Summarize stem results on matched tracks and compare clean/live conditions."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from research.separation_benchmark import DEFAULT, dump

ScoreKey = tuple[str, str, str]  # method, stem, metric
Scores = dict[ScoreKey, dict[str, float]]


def load_scores(root: Path, prefix: str) -> Scores:
    scores: Scores = defaultdict(dict)
    for path in sorted(root.glob(f"*/{prefix}-*.json")):
        result = json.loads(path.read_text())
        track = result.get("track", path.parent.name)
        for stem, row in result["scores"].items():
            for metric in ("sdr_db", "si_sdr_db"):
                value = row.get(metric)
                if value is not None and np.isfinite(value):
                    scores[result["method"], stem, metric][track] = float(value)
    return dict(scores)


def stats(values: list[float]) -> dict[str, float | int]:
    return {
        "n": len(values),
        "median": float(np.median(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": min(values),
        "max": max(values),
    }


def paired(left: dict[str, float], right: dict[str, float]) -> dict[str, Any]:
    common = sorted(left.keys() & right.keys())
    if not common:
        return {}
    a = [left[k] for k in common]
    b = [right[k] for k in common]
    delta = [y - x for x, y in zip(a, b, strict=True)]
    return {
        "left": stats(a),
        "right": stats(b),
        "delta": stats(delta),
        "wins": sum(x > 0 for x in delta),
        "per_track": {
            k: {"left": left[k], "right": right[k], "delta": right[k] - left[k]} for k in common
        },
    }


def summarize(scores: Scores, clean: Scores | None, baseline: str) -> dict[str, Any]:
    result = {}
    for key, by_track in sorted(scores.items()):
        _method, stem, metric = key
        baseline_values = scores.get((baseline, stem, metric), {})
        row: dict[str, Any] = {
            "absolute": stats(list(by_track.values())),
            "tracks": by_track,
            "vs_baseline": paired(baseline_values, by_track),
        }
        if clean is not None:
            row["vs_clean"] = paired(clean.get(key, {}), by_track)
        result["/".join(key)] = row
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--clean", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--priority", action="store_true")
    parser.add_argument("--baseline", default=DEFAULT)
    args = parser.parse_args()
    prefix = "priority-metrics" if args.priority else "metrics"
    scores = load_scores(args.runs, prefix)
    clean = load_scores(args.clean, prefix) if args.clean else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dump(args.output, summarize(scores, clean, args.baseline))


if __name__ == "__main__":
    main()
