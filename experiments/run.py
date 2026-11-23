"""Run one frozen local benchmark or inspect a disjoint development pack."""

import json
import platform
from argparse import ArgumentParser
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType

from common import (
    Json,
    average,
    canonical,
    file_hash,
    fingerprint,
    load,
    paired_metrics,
)

HERE = Path(__file__).resolve().parent


def evaluator_sources(bench: ModuleType) -> dict[str, str]:
    source_paths = [
        HERE / "common.py",
        HERE / "run.py",
        Path(bench.__file__),
        *(bench.PROJECT / name for name in bench.SOURCE_FILES),
        *getattr(bench, "MODEL_FILES", ()),
    ]
    return {str(path): file_hash(path) for path in source_paths}


def experiment(
    project: str, candidate: Json, split: str, baseline: Json | None = None
) -> Json:
    spec_path = HERE / "specs" / f"{project}.json"
    spec = load(spec_path)
    bench = import_module(project)
    resolved_baseline = bench.DEFAULT_BASELINE if baseline is None else baseline
    cases = spec[split]
    if {case["seed"] for case in spec["holdout"]} & {
        case["seed"] for case in spec["development"]
    }:
        raise ValueError("A development group also appears in the holdout")
    rows = []
    source_hashes = evaluator_sources(bench)
    with TemporaryDirectory(prefix=f".{project}-", dir=Path.cwd()) as temporary:
        for index, case in enumerate(cases):
            folder = Path(temporary) / f"{index + 1:02}"
            folder.mkdir()
            rows.append(bench.run(case, resolved_baseline, candidate, folder))
    if any(file_hash(Path(path)) != digest for path, digest in source_hashes.items()):
        raise ValueError("An evaluator or owning source changed during the benchmark")
    signed_gains = [
        row["candidate"]["score"] - row["baseline"]["score"] for row in rows
    ]
    repeat_gaps = [
        abs(row["baseline"]["score"] - row["baseline_repeat"]["score"]) for row in rows
    ]
    strata = {}
    for row in rows:
        group = row["case"].get("family", row["case"].get("mode", "all"))
        subset = strata.setdefault(group, [])
        subset.append(row)
    runtime = {"python": platform.python_version(), "platform": platform.platform()}
    for package in ("numpy", "scipy", "soundfile", "mido", "onnxruntime"):
        try:
            runtime[package] = version(package)
        except PackageNotFoundError:
            continue
    subgroup_metrics = {
        name: {
            field: paired_metrics(subset, field) for field in ("baseline", "candidate")
        }
        for name, subset in strata.items()
    }
    comparison = {}
    for field in ("baseline", "candidate"):
        comparison[field] = paired_metrics(rows, field) | {
            f"group.{group}.{metric}": measure
            for group, results in subgroup_metrics.items()
            for metric, measure in results[field].items()
        }
    return {
        "split": split,
        "evidence_kind": "known-answer generated data",
        "generator": spec["generator"],
        "case_manifest_sha256": file_hash(spec_path),
        "case_group_sha256": fingerprint(cases),
        "materialized_inputs_sha256": fingerprint(
            [row["input_sha256"] for row in rows]
        ),
        "labels_sha256": fingerprint([row["labels"] for row in rows]),
        "runtime": runtime,
        "source_sha256": source_hashes,
        "baseline_score": average([row["baseline"]["score"] for row in rows]),
        "candidate_score": average([row["candidate"]["score"] for row in rows]),
        "baseline_metrics": comparison["baseline"],
        "candidate_metrics": comparison["candidate"],
        "paired_gain": {
            "minimum": min(signed_gains),
            "maximum": max(signed_gains),
            "mean": average(signed_gains),
            "wins": sum(gain > 0 for gain in signed_gains),
            "cases": len(rows),
        },
        "baseline_repeat_max_score_difference": max(repeat_gaps),
        "strata": subgroup_metrics,
        "cases": rows,
    }


def evaluate(request: Json) -> Json:
    project = request["project"]
    spec_path = HERE / "specs" / f"{project}.json"
    if not spec_path.is_file():
        return {"outcome": "blocked", "reason": request["input"]["missing_evidence"]}
    spec = load(spec_path)
    if (
        request["input"]["case_manifest_sha256"] != file_hash(spec_path)
        or request["evaluation"]["holdout_id"]
        != f"{spec['generator']}-{fingerprint(spec['holdout'])}"
    ):
        raise ValueError("Frozen request does not match the reserved case manifest")
    bench = import_module(project)
    if (
        request["evaluation"]["evaluator_id"]
        != f"{project}-{fingerprint(evaluator_sources(bench))}"
    ):
        raise ValueError("Evaluator or owning source differs from the frozen request")
    evidence = experiment(project, request["candidate"], "holdout", request["baseline"])
    if (
        evidence["baseline_repeat_max_score_difference"]
        >= request["evaluation"]["min_gain"]
    ):
        return {
            "outcome": "blocked",
            "reason": "Baseline repeat variation meets or exceeds the frozen minimum gain",
        }
    path = Path("benchmark.json")
    with path.open("xb") as stream:
        stream.write(
            canonical(
                {
                    "schema": "local-benchmark-preset/v1",
                    "project": project,
                    "benchmark": request["benchmark"],
                    "candidate": request["candidate"],
                    "baseline": request["baseline"],
                    "input": request["input"],
                    "evaluation": request["evaluation"],
                    "evidence": evidence,
                }
            )
            + b"\n"
        )
    return {
        "outcome": "evaluated",
        "artifact": path.name,
        **{
            key: evidence[key]
            for key in (
                "baseline_score",
                "candidate_score",
                "baseline_metrics",
                "candidate_metrics",
            )
        },
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument(
        "--develop", action="store_true", help="Use development groups only"
    )
    args = parser.parse_args()
    request = load(args.request)
    if args.develop:
        result = experiment(
            request["project"],
            request["candidate"],
            "development",
            request.get("baseline"),
        )
    else:
        try:
            result = evaluate(request)
        except (FileNotFoundError, ModuleNotFoundError) as error:
            result = {"outcome": "blocked", "reason": str(error)}
    print(json.dumps(result, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
