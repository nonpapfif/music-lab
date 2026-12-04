"""Frozen test scoring and release gate for round 3 live guitar separation candidates."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from research.live_round2 import MEGA, SW_ID, delivered, paired, score
from research.separation_benchmark import Audio, read_audio

TUNING = (("round2", "validation"),)
TEST_COHORTS = (("round2", "test"), ("round2b", "test"), ("round2c", "test"))
METRICS = ("sdr_db", "si_sdr_db", "active_sdr_db")
GATE_METRICS = ("sdr_db", "si_sdr_db")
BONFERRONI_LEVEL = 1 - 0.05 / 3
BOOTSTRAP_SEED = 642
BOOTSTRAP_DRAWS = 10_000
BASELINE_TOLERANCE_DB = 1e-6


@dataclass(frozen=True)
class Case:
    cohort: str
    split: str
    track: str
    codec: str
    synth_active: bool
    root: Path

    @property
    def rendered(self) -> Path:
        return self.root / self.cohort / "rendered" / self.split / self.track

    @property
    def runs(self) -> Path:
        return self.root / self.cohort / "runs" / self.split / self.track

    @property
    def mixture(self) -> Path:
        return self.rendered / "mixture.wav"

    @property
    def frames(self) -> int:
        return int(sf.info(self.mixture).frames)

    def stems(self, model: str) -> dict[str, Audio]:
        frames = self.frames
        return {
            path.stem: read_audio(path, frames)
            for path in sorted((self.runs / model).glob("*.wav"))
        }

    def baseline_scores(self) -> dict[str, Any]:
        receipt = json.loads((self.runs / "scores.json").read_text())
        return dict(receipt["scores"]["guitar"]["sw"])


def cases(root: Path, groups: Iterable[tuple[str, str]]) -> list[Case]:
    result = []
    for cohort, split in groups:
        manifest = json.loads((root / cohort / "frozen-dataset.json").read_text())
        result += [
            Case(cohort, split, row["track"], row["codec"], row["synth_active"], root)
            for row in manifest["tracks"]
            if row["split"] == split
        ]
    names = [case.track for case in result]
    if len(set(names)) != len(names):
        raise ValueError("Track appears in more than one cohort")
    return result


Estimator = Callable[[Case, Audio, dict[str, Audio], dict[str, Audio]], Audio]


def score_case(case: Case, name: str, estimator: Estimator) -> dict[str, Any]:
    """Score baseline and candidate with identical delivery gain and metrics."""
    frames = case.frames
    mixture = read_audio(case.mixture, frames)
    reference = read_audio(case.rendered / "guitar.wav", frames)
    sw, mega = case.stems(SW_ID), case.stems(MEGA)
    baseline = score(reference, delivered(sw["guitar"]))
    stored = case.baseline_scores()
    for metric in METRICS:
        if abs(baseline[metric] - stored[metric]) > BASELINE_TOLERANCE_DB:
            raise ValueError(f"Baseline differs from round 2 receipt: {case.track} {metric}")
    estimate = estimator(case, mixture, sw, mega)
    if estimate.shape != mixture.shape:
        raise ValueError(f"Candidate shape differs: {case.track}")
    trial = score(reference, delivered(estimate))
    keep = (*METRICS, "reference_floor_rms")
    return {
        "track": case.track,
        "cohort": case.cohort,
        "split": case.split,
        "codec": case.codec,
        "synth_active": case.synth_active,
        "scores": {
            "guitar": {
                "sw": {key: baseline[key] for key in keep if key in baseline},
                name: {key: trial[key] for key in keep if key in trial},
            }
        },
    }


def interval(differences: np.ndarray, level: float) -> list[float]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, len(differences), size=(BOOTSTRAP_DRAWS, len(differences)))
    means = differences[draws].mean(1)
    tail = (1 - level) / 2
    return [float(value) for value in np.quantile(means, [tail, 1 - tail])]


def summarize(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for metric in METRICS:
        values = paired(rows, "guitar", name, metric)
        deltas = np.array(list(values["per_item_delta_db"].values()))
        values["bootstrap_bonferroni_ci_db"] = interval(deltas, BONFERRONI_LEVEL)
        result[metric] = values
    return result


def gate(summary: dict[str, Any]) -> dict[str, Any]:
    """FROZEN.md: both means >= 0 and one Bonferroni lower bound > 0."""
    not_worse = all(summary[metric]["mean_delta_db"] >= 0 for metric in GATE_METRICS)
    better = [
        metric for metric in GATE_METRICS if summary[metric]["bootstrap_bonferroni_ci_db"][0] > 0
    ]
    return {"not_worse": not_worse, "better": better, "passes": not_worse and bool(better)}


def report(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    pooled = summarize(rows, name)
    strata: dict[str, Any] = {}
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        for key in (row["cohort"], row["codec"], "synth" if row["synth_active"] else "no-synth"):
            groups.setdefault(key, []).append(row)
    for key, members in sorted(groups.items()):
        strata[key] = {
            metric: {
                field: paired(members, "guitar", name, metric)[field]
                for field in ("n", "mean_delta_db", "median_delta_db", "bootstrap_95_ci_db")
            }
            for metric in METRICS
        }
    return {"candidate": name, "pooled": pooled, "strata": strata, "gate": gate(pooled)}
