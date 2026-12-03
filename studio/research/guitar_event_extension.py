"""Second validation attempt: prove held targets that outlast the 2.6s feature window."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from acoustic.guitar_event_model import load_model
from research.guitar_event_score import (
    THRESHOLDS,
    Record,
    item_eval,
    predicted,
    summarize_validation,
)
from research.guitar_event_train import items


def affected(item: Record, model: Record) -> bool:
    return any(
        m["confidence"] >= THRESHOLDS[0] and any(n.end > e.end + 0.06 for n in e.fragments)
        for e, m in predicted(item, model, "bend")
    )


def evaluate(job: tuple[Record, Record, Record, str]) -> Record:
    return item_eval(job, extend=True)


def run(features: Path, model_path: Path, baseline: Path, output: Path, workers: int) -> None:
    model = load_model(model_path)
    data = items(features)
    profile = json.loads((Path(__file__).parents[1] / "profiles/band-live.json").read_text())
    output.mkdir(exist_ok=True, parents=True)
    prior = json.loads(baseline.read_text())
    if len(prior) != len(data):
        raise ValueError("Incomplete baseline validation")
    jobs = [(r, model, profile, "bend") for r in data if affected(r, model)]
    print("Affected recordings:", len(jobs), flush=True)
    changed = {}
    with ProcessPoolExecutor(workers) as pool:
        for future in as_completed([pool.submit(evaluate, job) for job in jobs]):
            row = future.result()
            changed[row["cohort"], row["id"]] = row
            dest = output / "items" / row["cohort"] / (row["id"] + ".json")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(row))
            print(row["cohort"], row["id"], flush=True)
    result = [changed.get((row["cohort"], row["id"]), row) for row in prior]
    (output / "per-item.json").write_text(json.dumps(result, indent=2))
    (output / "summary.json").write_text(json.dumps(summarize_validation(result, "bend"), indent=2))
    (output / "affected.json").write_text(
        json.dumps([{"id": r["id"], "cohort": r["cohort"]} for r in changed.values()], indent=2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("features", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    run(args.features, args.model, args.baseline, args.output, args.workers)
