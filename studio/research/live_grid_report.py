"""Summarize paired live-grid scores without fitting or selecting a tracker."""

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from research.live_grid_eval import save

Record = dict[str, Any]
METRICS = ("beat_f", "downbeat_f", "cmlt", "tempo_error", "tempo_correct", "fallback")


def stats(values: list[float]) -> Record:
    return {
        "mean": float(np.mean(values)),
        "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "n": len(values),
    }


def summarize(base: list[Record], candidates: dict[str, list[Record]]) -> Record:
    lookup = {(r["id"], r["condition"]): r for r in base}
    results: Record = {}
    for method, rows in candidates.items():
        keys = {(r["id"], r["condition"]) for r in rows}
        if len(keys) != len(rows) or not keys <= lookup.keys():
            raise ValueError("Invalid paired candidate rows")
        method_results: Record = {}
        for condition in sorted({r["condition"] for r in rows}):
            subset = [r for r in rows if r["condition"] == condition]
            corresponding = [lookup[(r["id"], r["condition"])] for r in subset]
            method_results[condition] = {
                metric: {
                    "baseline": stats([float(r[metric]) for r in corresponding]),
                    "candidate": stats([float(r[metric]) for r in subset]),
                    "delta": stats(
                        [
                            float(r[metric]) - float(b[metric])
                            for r, b in zip(subset, corresponding, strict=True)
                        ]
                    ),
                }
                for metric in METRICS
            }
        # Resample independent source recordings, not paired condition renders.
        live = [r for r in rows if r["condition"] in ("live", "live-opus")]
        tracks = sorted({r["id"] for r in live})
        if len(live) != 2 * len(tracks):
            raise ValueError("Each source must have both live conditions")
        rng = np.random.default_rng(20261203)
        choices = rng.integers(len(tracks), size=(10000, len(tracks)))
        pooled: Record = {}
        by_track = {(r["id"], r["condition"]): r for r in live}
        for metric in METRICS:
            baseline = [
                float(np.mean([lookup[(ident, c)][metric] for c in ("live", "live-opus")]))
                for ident in tracks
            ]
            candidate = [
                float(np.mean([by_track[(ident, c)][metric] for c in ("live", "live-opus")]))
                for ident in tracks
            ]
            differences = np.asarray(candidate) - baseline
            interval = np.quantile(np.mean(differences[choices], axis=1), (0.025, 0.975))
            pooled[metric] = {
                "baseline": stats(baseline),
                "candidate": stats(candidate),
                "delta": stats(differences.tolist()) | {"paired_bootstrap_95": interval.tolist()},
            }
        method_results["combined_track_mean"] = pooled
        results[method] = method_results
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--dsp", type=Path, required=True)
    parser.add_argument("--cascade", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base = json.loads(args.baseline.read_text())
    candidates = {
        name: json.loads(path.read_text())
        for name, path in (("dsp", args.dsp), ("cascade", args.cascade))
    }
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "summary.json", summarize(base, candidates))
    with (args.output / "per-item.csv").open("x", newline="") as out:
        writer = csv.DictWriter(
            out, fieldnames=["method", "id", "condition", "source", "tempo", *METRICS]
        )
        writer.writeheader()
        for method, rows in {"baseline": base, **candidates}.items():
            for row in rows:
                writer.writerow(
                    {"method": method, **{k: row[k] for k in writer.fieldnames if k != "method"}}
                )


if __name__ == "__main__":
    main()
