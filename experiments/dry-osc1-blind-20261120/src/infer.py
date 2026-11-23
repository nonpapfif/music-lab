"""Predict one OSC1 engine and three knob values from the frozen model and a WAV."""

import argparse
import json
from pathlib import Path

import numpy as np

from features import FeatureExtractor, read_wav

REGRESSORS = ("neighbor", "inverse", "forward")


def nearest_by_engine(
    banks: np.ndarray, feature: np.ndarray
) -> tuple[int, np.ndarray, np.ndarray]:
    differences = banks - feature
    distances = np.einsum("ijk,ijk->ij", differences, differences)
    scores = np.partition(distances, 2, axis=1)[:, :3].mean(axis=1)
    engine_index = int(scores.argmin())
    return engine_index, differences[engine_index], distances[engine_index]


def regress(
    difference: np.ndarray, distance: np.ndarray, labels: np.ndarray, bounds: np.ndarray
) -> np.ndarray:
    """Evaluate local estimators on a neighborhood of example sounds."""
    count = min(24, len(labels))
    indices = np.argpartition(distance, count - 1)[:count]
    distance = distance[indices]
    offsets = difference[indices]
    knobs = labels[indices]
    order = np.argsort(distance)
    distance, offsets, knobs = distance[order], offsets[order], knobs[order]
    closest_distance = distance[0]
    bandwidth = max(distance[min(7, count - 1)] - closest_distance, 1e-12)
    weights = np.exp(-2.0 * (distance - closest_distance) / bandwidth)
    weights /= weights.sum()
    weighted_knobs = weights @ knobs

    mean_audio = weights @ offsets
    root_weights = np.sqrt(weights)
    audio_centered = (offsets - mean_audio) * root_weights[:, None]
    knob_centered = (knobs - weighted_knobs) * root_weights[:, None]
    gram = audio_centered @ audio_centered.T
    ridge = max(0.015 * np.trace(gram), 1e-12)
    inverse = np.linalg.solve(gram + ridge * np.eye(count), knob_centered)
    inverse_knobs = weighted_knobs - (mean_audio @ audio_centered.T) @ inverse

    local = np.linalg.solve(
        knob_centered.T @ knob_centered + 1e-5 * np.eye(3),
        knob_centered.T @ audio_centered,
    )
    base = weighted_knobs
    target = -mean_audio
    normal = local @ local.T
    forward = np.linalg.solve(
        normal + (np.trace(normal) * 0.003 + 1e-9) * np.eye(3), local @ target
    )
    forward_knobs = base + forward
    return np.clip(
        np.asarray((weighted_knobs, inverse_knobs, forward_knobs)),
        bounds[:, 0],
        bounds[:, 1],
    )


def infer(wav_path: Path, model_path: Path) -> dict[str, str | list[float]]:
    audio, rate = read_wav(wav_path)
    with np.load(model_path, allow_pickle=False) as model:
        if rate != model["sample_rate"].item():
            raise ValueError("WAV sample rate differs from the public render contract")
        raw = FeatureExtractor(rate, model["notes"])(audio)
        feature = (raw - model["feature_mean"]) * model["metric"]
        engine, differences, distances = nearest_by_engine(model["banks"], feature)
        values = regress(
            differences, distances, model["knobs"][engine], model["bounds"]
        )
        knobs = values[int(model["regressor"][engine])]
        return {"engine": str(model["engines"][engine]), "knobs": knobs.tolist()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(infer(args.wav, args.model), allow_nan=False))


if __name__ == "__main__":
    main()
