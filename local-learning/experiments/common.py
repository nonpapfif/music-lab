"""Shared serialization and metrics for the local benchmark adapters."""

import json
import os
import sys
from collections.abc import Sequence
from hashlib import file_digest, sha256
from pathlib import Path
from typing import Any

PROJECTS = Path(__file__).resolve().parents[2] / "projects"
REARRANGE_ASSETS = Path(
    os.environ.get("MCOPY_ASSETS_ROOT", Path.home() / "Music" / "rearrange")
).expanduser().absolute()
Json = dict[str, Any]


def use_project(name: str) -> Path:
    path = PROJECTS / name
    if not path.is_dir():
        raise FileNotFoundError(f"Missing project checkout: {path}")
    sys.path.insert(0, str(path))
    return path


def load(path: Path) -> Json:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object: {path}")
    return value


def canonical(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def fingerprint(value: Any) -> str:
    return sha256(canonical(value)).hexdigest()


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def average(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("No cases to score")
    return sum(values) / len(values)


def match_times(
    truth: Sequence[float], predicted: Sequence[float], tolerance: float
) -> list[tuple[int, int]]:
    """Pair ordered times one-to-one, maximizing match count before minimizing error."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    if not truth or not predicted:
        return []
    distances = np.abs(np.asarray(truth)[:, None] - np.asarray(predicted))
    invalid = (max(len(truth), len(predicted)) + 1) * (1 + tolerance)
    rows, columns = linear_sum_assignment(
        np.where(distances <= tolerance, distances, invalid)
    )
    return [
        (int(row), int(column))
        for row, column in zip(rows, columns, strict=True)
        if distances[row, column] <= tolerance
    ]


def paired_metrics(rows: list[Json], field: str) -> dict[str, float]:
    metrics = {}
    for name in rows[0][field]["metrics"]:
        values = [row[field]["metrics"][name] for row in rows]
        eligible = [value for value in values if value is not None]
        if eligible:
            metrics[name] = average(eligible)
    return metrics
