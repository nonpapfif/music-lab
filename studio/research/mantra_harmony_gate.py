"""Replay stored vocal-harmony predictions through the opt-in Mantra gate and score it."""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

from acoustic.mantra_harmony import CONFIDENCE_THRESHOLD, Note, confidence, harmony_candidate

LATENCY = 0.055
Row = dict[str, Any]


def exact(candidate: Row, record: Row) -> float:
    """Mantra preset exactness on (scale, effective shift) sets, as in preset readback."""
    if candidate["mode"] == "chromatic":
        scale = 0
    else:
        scale = 2 if candidate["key"]["mode"] == "minor" else 1
    predicted = {(scale, v["shift"]) for v in candidate["voices"] if v["shift"]}
    return float(predicted == {(record["scale"], s) for s in record["shifts"]})


def features(source: Path, condition: str, method: str = "A1-default") -> list[Row]:
    rows = []
    for line in source.read_text().splitlines():
        r = json.loads(line)
        if r["method"] != method or r["condition"] != condition:
            continue
        lead = [Note(**n) for n in r["lead"]]
        backing = [
            Note(max(0.0, n["start"] - LATENCY), n["end"] - LATENCY, n["pitch"], n["score"])
            for n in r["backing"]
            if n["end"] > LATENCY
        ]
        stored = r["candidate"]["0.35"]
        c = harmony_candidate(lead, backing, stored["key"])
        if (c["mode"], c["voices"]) != (stored["mode"], stored["voices"]):
            raise ValueError(f"Candidate does not reproduce stored prediction: {r['id']}")
        rows.append(
            {
                "id": r["id"],
                "group": r["group"],
                "condition": condition,
                "voice_count": r["voice_count"],
                "scale": r["scale"],
                "shifts": r["shifts"],
                "mode": c["mode"],
                "voices": c["voices"],
                "confidence": confidence(c),
                "correct": exact(c, r),
            }
        )
    return rows


def bootstrap(
    rows: list[Row], stat: Callable[[list[Row]], float | None], n: int = 2000
) -> tuple[float, float]:
    groups = sorted({r["group"] for r in rows})
    by_group = {g: [r for r in rows if r["group"] == g] for g in groups}
    rng = random.Random(0)
    values = []
    for _ in range(n):
        sample = [r for g in (rng.choice(groups) for _ in groups) for r in by_group[g]]
        value = stat(sample)
        if value is not None:
            values.append(value)
    values.sort()
    return values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]


def summarize(rows: list[Row], baseline: dict[tuple[str, str], float], threshold: float) -> Row:
    for r in rows:
        r["emit"] = bool(r["voices"]) and r["confidence"] >= threshold
        r["schema3"] = baseline[(r["id"], r["condition"])]

    def emitted(sample: list[Row]) -> list[Row]:
        return [r for r in sample if r["emit"]]

    def precision(sample: list[Row]) -> float | None:
        e = emitted(sample)
        return sum(r["correct"] for r in e) / len(e) if e else None

    def versus_schema3(sample: list[Row]) -> float | None:
        e = emitted(sample)
        return sum(r["correct"] - r["schema3"] for r in e) / len(e) if e else None

    def versus_ungated(sample: list[Row]) -> float | None:
        p = precision(sample)
        return None if p is None else p - sum(r["correct"] for r in sample) / len(sample)

    e = emitted(rows)
    return {
        "n": len(rows),
        "groups": len({r["group"] for r in rows}),
        "emitted": len(e),
        "abstention": 1 - len(e) / len(rows),
        "precision": precision(rows),
        "precision_ci": bootstrap(rows, precision),
        "schema3_on_emitted": sum(r["schema3"] for r in e) / len(e) if e else None,
        "paired_vs_schema3": versus_schema3(rows),
        "paired_vs_schema3_ci": bootstrap(rows, versus_schema3),
        "ungated_exact": sum(r["correct"] for r in rows) / len(rows),
        "schema3_exact": sum(r["schema3"] for r in rows) / len(rows),
        "precision_minus_ungated": versus_ungated(rows),
        "precision_minus_ungated_ci": bootstrap(rows, versus_ungated),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="New JSON summary")
    p.add_argument("--predictions", nargs="+", required=True, help="PATH:CONDITION")
    p.add_argument("--presets", type=Path, nargs="+", required=True, help="Schema-3 metrics")
    p.add_argument("--threshold", type=float, default=CONFIDENCE_THRESHOLD)
    a = p.parse_args()
    rows = []
    for spec in a.predictions:
        path, condition = spec.rsplit(":", 1)
        rows += features(Path(path), condition)
    baseline = {}
    for path in a.presets:
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r["method"] == "B0":
                baseline[(r["id"], r["condition"])] = r["metrics"]["preset_exact"]
    result = {"threshold": a.threshold, "pooled": summarize(rows, baseline, a.threshold)}
    for condition in sorted({r["condition"] for r in rows}):
        subset = [r for r in rows if r["condition"] == condition]
        result[condition] = summarize(subset, baseline, a.threshold)
    result["items"] = rows
    with a.output.open("x") as stream:
        json.dump(result, stream, indent=1)
    print(json.dumps({k: v for k, v in result.items() if k != "items"}, indent=1))


if __name__ == "__main__":
    main()
