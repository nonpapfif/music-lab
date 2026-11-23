"""Score first-audible reverb timing on the archived Mantra 1.2.1 AU sweep."""

import csv
import json
from argparse import ArgumentParser
from pathlib import Path

from common import PROJECTS, Json, average, canonical, file_hash, fingerprint, load

HERE = Path(__file__).resolve().parent
PROJECT = PROJECTS / "mantra-vocal"
DATA = PROJECT / "references/fx-sweep.csv"
METHOD = PROJECT / "scripts/measure_fx.py"
SPEC = HERE / "specs/mantra-reverb-archived.json"


def level_rows(modes: list[str], levels: list[str]) -> list[Json]:
    with DATA.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    selected = []
    for mode in modes:
        for level in levels:
            matching = [
                row
                for row in rows
                if (row["mode"], row["level"], row["control"]) == (mode, level, "Reverb Pre-Delay")
            ]
            if len(matching) != 1:
                raise ValueError(f"Expected one measured setting for {mode} at {level}")
            row = matching[0]
            if row["mismatch"] or int(row["n"]) < 3 or not row["first_echo_ms"]:
                raise ValueError(f"Missing repeat or AU read-back for {mode} at {level}")
            display, unit = row["display_value"].split()
            if unit != "ms":
                raise ValueError(f"Unexpected time unit: {unit}")
            selected.append(
                {
                    "mode": mode,
                    "level": float(level),
                    "repeats": int(row["n"]),
                    "display_ms": float(display),
                    "median_measured_ms": float(row["first_echo_ms"]),
                }
            )
    return selected


def score(rows: list[Json], settings: Json) -> tuple[float, Json, list[Json]]:
    if set(settings) != {"offset_ms"} or not 0 <= settings["offset_ms"] <= 30:
        raise ValueError("Unsupported reverb timing offset")
    predictions = []
    by_mode: dict[str, list[float]] = {}
    for row in rows:
        expected = row["display_ms"] + settings["offset_ms"]
        error = abs(expected - row["median_measured_ms"])
        predictions.append({**row, "predicted_ms": expected, "absolute_error_ms": error})
        by_mode.setdefault(row["mode"].lower(), []).append(error)
    metrics = {f"{mode}_negative_mae_ms": -average(errors) for mode, errors in by_mode.items()}
    metrics["negative_max_error_ms"] = -max(row["absolute_error_ms"] for row in predictions)
    return -average([average(errors) for errors in by_mode.values()]), metrics, predictions


def evaluate(request: Json) -> Json:
    spec = load(SPEC)
    if set(spec["development_modes"]) & set(spec["holdout_modes"]):
        raise ValueError("An effect mode appears in both data groups")
    input_paths = {"case_manifest_sha256": SPEC, "archive_sha256": DATA, "method_sha256": METHOD}
    source_digests = {name: file_hash(path) for name, path in input_paths.items()}
    if source_digests != {key: request["input"][key] for key in input_paths}:
        raise ValueError("Frozen Mantra inputs differ from the request")
    holdout = {"modes": spec["holdout_modes"], "levels": spec["levels"], "archive": file_hash(DATA)}
    if request["evaluation"]["holdout_id"] != f"mantra-1.2.1-au-{fingerprint(holdout)}":
        raise ValueError("Mantra holdout identity does not match the request")
    levels = spec["levels"]
    development = level_rows(spec["development_modes"], levels)
    holdout_rows = level_rows(spec["holdout_modes"], levels)
    baseline_score, baseline_metrics, baseline_rows = score(holdout_rows, request["baseline"])
    candidate_score, candidate_metrics, candidate_rows = score(holdout_rows, request["candidate"])
    if source_digests != {name: file_hash(path) for name, path in input_paths.items()}:
        raise ValueError("Measurement inputs changed during evaluation")
    evidence = {
        "kind": "retrospective measured comparison across disjoint reverb modes",
        "runtime": "Mantra 1.2.1 AU archived render, 48 kHz, mono in and stereo out",
        "limitations": [
            "The same synthetic probe was used in all modes.",
            "The archive contains medians from three AU instances for each setting.",
            "Per-repeat timing dispersion and independent vocal phrase audio are unavailable.",
            "The source table predates this evaluator and was already available to the designer.",
        ],
        "source_sha256": {
            **source_digests,
            "adapter": file_hash(Path(__file__)),
            "common": file_hash(HERE / "common.py"),
        },
        "development": development,
        "baseline": baseline_rows,
        "candidate": candidate_rows,
    }
    path = Path("benchmark.json")
    with path.open("xb") as stream:
        stream.write(
            canonical(
                {
                    "schema": "local-benchmark-preset/v1",
                    **{
                        key: request[key]
                        for key in (
                            "project",
                            "benchmark",
                            "candidate",
                            "baseline",
                            "input",
                            "evaluation",
                        )
                    },
                    "evidence": evidence,
                }
            )
            + b"\n"
        )
    return {
        "outcome": "evaluated",
        "artifact": path.name,
        "baseline_score": baseline_score,
        "candidate_score": candidate_score,
        "baseline_metrics": baseline_metrics,
        "candidate_metrics": candidate_metrics,
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    args = parser.parse_args()
    try:
        result = evaluate(load(args.request))
    except FileNotFoundError as error:
        result = {"outcome": "blocked", "reason": str(error)}
    print(json.dumps(result, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
