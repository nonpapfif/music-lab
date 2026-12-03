"""Regenerate validation tables from saved actual TAB per-item receipts."""

import argparse
import json
from pathlib import Path
from typing import Any

from research.guitar_event_score import THRESHOLDS, summarize_validation

Record = dict[str, Any]


def interval(value: list[float] | None) -> str:
    return "n/a" if value is None else f"[{value[0]:.3f}, {value[1]:.3f}]"


def tables(root: Path) -> str:
    sources = [
        ("v1 bend", "bend", root / "validation-v1/bend/per-item.json"),
        ("v2 sustained bend", "bend", root / "validation-v2-bend-retry/per-item.json"),
        ("v1 slide", "slide", root / "validation-v1/slide/per-item.json"),
        ("v1 vibrato", "vibrato", root / "validation-v1/vibrato/per-item.json"),
        ("v2 stable vibrato", "vibrato", root / "validation-v2-vibrato/per-item.json"),
        ("v1 hammer-on", "hammer_on", root / "validation-v1/hammer_on/per-item.json"),
    ]
    lines = [
        "# Actual TAB validation tables",
        "",
        "Every technique baseline has zero written marks. Values are per cohort/operating point.",
        "F1 gain is thus candidate F1. Precision intervals are exact conditional binomial 95%.",
        "Paired intervals use 2,000 recording resamples (16-second blocks for long files,",
        "player clusters for Oslo). Per-item counts are archived separately.",
    ]
    for name, kind, path in sources:
        if not path.is_file():
            continue
        rows = json.loads(path.read_text())
        result = summarize_validation(rows, kind)
        lines.extend(
            [
                "",
                f"## {name}",
                "",
                (
                    "| Threshold | Cohort | Tolerance | TP/FP/FN | P | R | F1 | Precision 95% | "
                    "Paired 95% | Mean ± SD F1 | FP/min |"
                ),
                "|---:|---|---|---:|---:|---:|---:|---|---|---|---:|",
            ]
        )
        for threshold in map(str, THRESHOLDS):
            entry = result[threshold]
            for cohort, rules in entry["cohorts"].items():
                for rule, m in rules.items():
                    if rule == "onset100" and cohort not in ("test-p2-di", "test-p2-amp"):
                        continue
                    confidence = m.get("paired_player95") or m.get("paired16s95") or m["paired95"]
                    lines.append(
                        f"| {threshold} | {cohort} | {rule} | {m['tp']}/{m['fp']}/{m['fn']} | "
                        f"{m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | "
                        f"{interval(m['precision95'])} | {interval(confidence)} | "
                        f"{m['mean_f1']:.3f} ± {m['sd_f1']:.3f} | {m['fp_per_min']:.3f} |"
                    )
        passed = [t for t, entry in result.items() if entry["validation_pass"]]
        lines.extend(["", f"Validation gate: {passed or 'no passing threshold'}"])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(tables(args.experiment))
