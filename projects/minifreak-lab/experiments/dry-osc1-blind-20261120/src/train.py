"""Fit a local OSC1 model from public, seeded dry MiniFreak V renders."""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from dry_host import ENGINES, KNOB_BOUNDS, NOTES, SAMPLE_RATE, DryHost
from features import FeatureExtractor
from infer import REGRESSORS, nearest_by_engine, regress

_HOST = None
_EXTRACTOR = None


def init_worker() -> None:
    global _HOST, _EXTRACTOR
    _HOST = DryHost()
    _EXTRACTOR = FeatureExtractor(SAMPLE_RATE, np.asarray(NOTES, dtype=np.float64))


def render_engine(task: tuple[str, np.ndarray]) -> np.ndarray:
    engine, knob_array = task
    if _HOST is None or _EXTRACTOR is None:
        raise RuntimeError("Training worker has no host or feature extractor")
    started = time.monotonic()
    features = []
    for index, knobs in enumerate(knob_array, 1):
        proposed = tuple(float(knob) for knob in knobs)
        audio = _HOST.render(engine, proposed)
        features.append(_EXTRACTOR(audio))
        if index == 16 or index % 64 == 0 or index == len(knob_array):
            elapsed = time.monotonic() - started
            message = f"{engine}: {index}/{len(knob_array)} renders, {elapsed:.1f}s"
            print(message, file=sys.stderr, flush=True)
    return np.asarray(features)


def generate_corpus(
    engines: tuple[str, ...],
    labels: np.ndarray,
    workers: int,
) -> np.ndarray:
    tasks = list(zip(engines, labels, strict=True))
    if workers == 1:
        init_worker()
        return np.asarray([render_engine(task) for task in tasks])
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker) as pool:
        return np.asarray(list(pool.map(render_engine, tasks)))


def evaluate(
    engines: tuple[str, ...],
    banks: np.ndarray,
    fitting_knobs: np.ndarray,
    features: np.ndarray,
    labels: np.ndarray,
    bounds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    predictions = np.empty(features.shape[:2], dtype=int)
    estimates = np.empty((*features.shape[:2], len(REGRESSORS), 3))
    for engine, examples in enumerate(features):
        for sample, feature in enumerate(examples):
            predicted, offsets, distances = nearest_by_engine(banks, feature)
            predictions[engine, sample] = predicted
            estimates[engine, sample] = regress(
                offsets, distances, fitting_knobs[predicted], bounds
            )
    errors = np.abs(estimates - labels[:, :, None, :])
    return predictions == np.arange(len(engines))[:, None], errors


def fit(args: argparse.Namespace) -> None:
    engines = tuple(ENGINES)
    bounds = np.broadcast_to(np.asarray(KNOB_BOUNDS, dtype=np.float64), (3, 2))
    rng = np.random.default_rng(args.seed)
    total_per_engine = args.train_per_engine + 2 * args.holdout_per_engine
    shape = (len(engines), total_per_engine, 3)
    knobs = rng.uniform(bounds[:, 0], bounds[:, 1], size=shape)
    notes = np.asarray(NOTES, dtype=np.float64)
    extractor = FeatureExtractor(SAMPLE_RATE, notes)
    features = generate_corpus(engines, knobs, args.workers)
    first = args.train_per_engine
    second = first + args.holdout_per_engine

    train_features = features[:, :first]
    train_knobs = knobs[:, :first]
    mean = train_features.mean(axis=(0, 1))
    scale = train_features.std(axis=(0, 1))
    floor = np.maximum(np.abs(mean) * 0.025, 0.06)
    metric = extractor.weights / np.maximum(scale, floor)
    banks = (train_features - mean) * metric
    scaled = (features - mean) * metric

    correct, errors = evaluate(
        engines,
        banks,
        train_knobs,
        scaled[:, first:second],
        knobs[:, first:second],
        bounds,
    )
    method = []
    for row, success in zip(errors, correct, strict=True):
        tuning_errors = row[success] if np.any(success) else row
        method.append(int(tuning_errors.mean(axis=(0, 2)).argmin()))
    correct, errors = evaluate(
        engines, banks, train_knobs, scaled[:, second:], knobs[:, second:], bounds
    )
    chosen_errors = np.asarray(
        [row[:, index] for row, index in zip(errors, method, strict=True)]
    )
    report = {
        "seed": args.seed,
        "engines": list(engines),
        "bounds": bounds.tolist(),
        "sample_rate": SAMPLE_RATE,
        "public_midi_note_on_off": notes.tolist(),
        "training_renders": len(engines) * first,
        "estimator_selection_renders": len(engines) * args.holdout_per_engine,
        "held_out_renders": int(correct.size),
        "feature_count": int(features.shape[-1]),
        "near_silent_renders": int((features[:, :, -1] < np.log(1e-5)).sum()),
        "held_out_engine_accuracy": float(correct.mean()),
        "held_out_knob_mean_absolute_error_given_correct_engine": (
            float(chosen_errors[correct].mean()) if correct.any() else None
        ),
        "held_out_joint_success_knobs_within_0.05": float(
            (correct & (chosen_errors <= 0.05).all(axis=-1)).mean()
        ),
        "held_out_joint_success_knobs_within_0.10": float(
            (correct & (chosen_errors <= 0.10).all(axis=-1)).mean()
        ),
        "held_out_by_engine": {
            engine: {
                "regressor": REGRESSORS[method[index]],
                "near_silent_renders": int(
                    (features[index, :, -1] < np.log(1e-5)).sum()
                ),
                "engine_accuracy": float(correct[index].mean()),
                "knob_mean_absolute_error_given_correct_engine": (
                    chosen_errors[index][correct[index]].mean(axis=0).tolist()
                    if correct[index].any()
                    else None
                ),
                "joint_success_knobs_within_0.05": float(
                    (
                        correct[index] & (chosen_errors[index] <= 0.05).all(axis=-1)
                    ).mean()
                ),
                "joint_success_knobs_within_0.10": float(
                    (
                        correct[index] & (chosen_errors[index] <= 0.10).all(axis=-1)
                    ).mean()
                ),
            }
            for index, engine in enumerate(engines)
        },
    }
    args.model.parent.mkdir(parents=True, exist_ok=True)
    temporary_model = args.model.with_suffix(".tmp")
    with temporary_model.open("wb") as stream:
        np.savez_compressed(
            stream,
            engines=np.asarray(engines),
            bounds=bounds,
            notes=notes,
            sample_rate=SAMPLE_RATE,
            banks=banks,
            knobs=train_knobs,
            feature_mean=mean,
            metric=metric,
            regressor=np.asarray(method),
        )
    temporary_model.replace(args.model)
    report_path = args.model.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--train-per-engine", type=int, default=128)
    parser.add_argument("--holdout-per-engine", type=int, default=20)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.train_per_engine < 24 or args.holdout_per_engine < 1:
        parser.error("Expected at least 24 training and one holdout render per engine")
    if args.workers < 1:
        parser.error("Expected at least one worker")
    fit(args)


if __name__ == "__main__":
    main()
