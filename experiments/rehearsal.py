"""Measure acoustic alignment precision, coverage and false acceptances."""

from pathlib import Path

import numpy as np
import soundfile as sf
from common import Json, file_hash, use_project

PROJECT = use_project("rehearsal-review")

from rehearsal_review import load_take, timing

SOURCE_FILES = ("rehearsal_review.py",)


def pulse_train(
    events: np.ndarray,
    gains: np.ndarray,
    rate: int,
    duration: float,
    rng: np.random.Generator,
) -> np.ndarray:
    result = np.zeros(round(duration * rate))
    t = np.arange(round(0.15 * rate)) / rate
    for event, gain in zip(events, gains, strict=True):
        start = round(float(event) * rate)
        if start < 0 or start + len(t) > len(result):
            continue
        hz = rng.uniform(146, 655)
        pulse = np.sin(2 * np.pi * hz * t) + 0.14 * rng.normal(0, 1, len(t))
        result[start : start + len(t)] += (
            pulse * gain * np.exp(-30 * t) * np.minimum(1, t / 0.007)
        )
    return result


def fixture(case: Json, folder: Path) -> tuple[np.ndarray, np.ndarray, int, Json]:
    rng = np.random.default_rng(case["seed"])
    rate = case["rate"]
    events = np.cumsum(rng.uniform(0.23, 0.67, 25))
    events = events[events < 7.8]
    strength = rng.uniform(0.08, 0.3, len(events))
    reference = pulse_train(events, strength, rate, 8, rng)
    nominal = 1.0
    delay = case.get("delay_ms")
    mode = case["mode"]
    if mode in ("matched", "dynamics"):
        perturb = (
            np.where(events < 4.0, -0.012, 0.012)
            if mode == "dynamics"
            else np.zeros(len(events))
        )
        gain = 0.65 if mode == "matched" else rng.uniform(0.55, 1.38, len(events))
        take = pulse_train(
            events + nominal + delay / 1000 + perturb, strength * gain, rate, 10, rng
        )
        take += rng.normal(0, 0.00015 if mode == "matched" else 0.002, len(take))
    elif mode == "silence":
        take = np.zeros(10 * rate)
    elif mode == "unrelated":
        take = pulse_train(rng.uniform(1.4, 8.5, len(events)), strength, rate, 10, rng)
    else:
        common = np.sort(rng.choice(len(events), size=len(events) // 2, replace=False))
        distractors = rng.uniform(1.25, 8.5, len(common))
        take = pulse_train(
            np.r_[events[common] + nominal + 0.245, distractors],
            np.r_[strength[common], rng.uniform(0.13, 0.29, len(common))],
            rate,
            10,
            rng,
        )
    reference_path = folder / "reference.wav"
    take_path = folder / "take.wav"
    sf.write(reference_path, reference, rate, subtype="PCM_24")
    sf.write(take_path, take, rate, subtype="PCM_24")
    ref, reference_hash = load_take(reference_path, rate)
    candidate_take, take_hash = load_take(take_path, rate)
    return (
        ref,
        candidate_take,
        round(nominal * rate),
        {
            "reference_sha256": reference_hash,
            "take_sha256": take_hash,
            "delay_ms": delay,
            "nominal_window_starts_seconds": [0.0, 4.0],
            "signed_window_perturbation_ms": [-12, 12]
            if mode == "dynamics"
            else [0, 0]
            if delay is not None
            else [],
        },
    )


def review(
    reference: np.ndarray, take: np.ndarray, rate: int, nominal: int
) -> Json | None:
    try:
        _, result = timing(reference, take, rate, nominal, None)
    except ValueError as error:
        if "Automatic alignment is inconclusive" not in str(error):
            raise
        return None
    return result


def score(truth: Json, result: Json | None) -> Json:
    known_delay = truth["delay_ms"]
    accepted = result is not None
    error = (
        abs(result["applied_delay_ms"] - known_delay)
        if result is not None and known_delay is not None
        else None
    )
    correct = accepted and error is not None and error <= 30
    withheld = not accepted and known_delay is None
    coverage = float(accepted) if known_delay is not None else None
    no_false_accept = float(
        not (known_delay is None and accepted)
        and not (error is not None and error > 30)
    )
    absolute_window_errors = []
    if result is not None and known_delay is not None:
        for row, perturbation in zip(
            result.get("windows", []),
            truth["signed_window_perturbation_ms"],
            strict=False,
        ):
            if row["residual_ms"] is None:
                continue
            actual = result["applied_delay_ms"] - known_delay + row["residual_ms"]
            absolute_window_errors.append(abs(actual - perturbation))
    window_quality = (
        sum(max(0.0, 1 - error / 40) for error in absolute_window_errors)
        / len(truth["signed_window_perturbation_ms"])
        if known_delay is not None
        else None
    )
    quality = (
        max(0.0, 1 - error / 120) if correct and error is not None else float(withheld)
    )
    spurious = known_delay is None and accepted or error is not None and error > 30
    return {
        "score": 0.65 * float(correct or withheld)
        + 0.25 * quality
        + 0.1 * no_false_accept,
        "metrics": {
            "valid_coverage": coverage,
            "no_false_acceptance": no_false_accept,
            "window_quality": window_quality,
        },
        "median_window_error_ms": float(np.median(absolute_window_errors))
        if absolute_window_errors
        else None,
        "p90_window_error_ms": float(np.percentile(absolute_window_errors, 90))
        if absolute_window_errors
        else None,
        "scored_windows": len(absolute_window_errors),
        "accepted": accepted,
        "confidently_wrong": spurious,
        "absolute_delay_error_ms": error,
        "analysis": result,
    }


DEFAULT_BASELINE = {"correlation_floor": 0.35}


def apply_gate(result: Json | None, settings: Json) -> Json | None:
    if (
        set(settings) != {"correlation_floor"}
        or not 0.35 <= settings["correlation_floor"] <= 1
    ):
        raise ValueError("Unsupported alignment confidence preset")
    return (
        result
        if result is not None
        and result["onset_correlation"] >= settings["correlation_floor"]
        else None
    )


def run(case: Json, baseline: Json, candidate: Json, folder: Path) -> Json:
    reference, take, nominal, truth = fixture(case, folder)
    incumbent = apply_gate(review(reference, take, case["rate"], nominal), baseline)
    replay = apply_gate(review(reference, take, case["rate"], nominal), baseline)
    tested = apply_gate(review(reference, take, case["rate"], nominal), candidate)
    wrong = score(truth, {"applied_delay_ms": 9999})
    if wrong["metrics"]["no_false_acceptance"] or wrong["score"]:
        raise ValueError("Alignment evaluator accepted a deliberately wrong offset")
    return {
        "case": case,
        "input_sha256": file_hash(folder / "take.wav"),
        "labels": truth,
        "baseline": score(truth, incumbent),
        "baseline_repeat": score(truth, replay),
        "candidate": score(truth, tested),
        "negative_control_score": wrong["score"],
    }
