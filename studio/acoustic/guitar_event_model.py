"""Portable inference for research guitar classifiers; no sklearn runtime dependency."""

import json
from pathlib import Path
from typing import Any

import numpy as np

from .features import Audio
from .guitar_events import FEATURES

EVENT_METHOD = "guitar-event-v1"
CLASSES = ("bend", "slide", "vibrato", "hammer_on")


def load_model(path: Path) -> dict[str, Any]:
    model = json.loads(path.read_text())
    if tuple(model["features"]) != FEATURES or model["method"] != EVENT_METHOD:
        raise ValueError("Unknown guitar event feature schema")
    return model


def probabilities(model: dict[str, Any], values: Audio) -> Audio:
    if values.ndim != 2 or values.shape[1] != len(FEATURES):
        raise ValueError("Incorrect feature matrix shape")
    if model["family"] == "logistic":
        logits = (values - model["mean"]) / model["scale"] @ np.asarray(model["coef"])
        logits += model["intercept"]
    elif model["family"] == "boosted":
        logits = np.full(len(values), model["initial"], dtype=np.float64)
        x = values.astype(np.float32)
        rows = np.arange(len(values))
        for tree in model["trees"]:
            feature, threshold, left, right, leaf = (
                np.asarray(tree[k]) for k in ("feature", "threshold", "left", "right", "value")
            )
            nodes = np.zeros(len(values), dtype=np.int64)
            while np.any(left[nodes] >= 0):
                active = left[nodes] >= 0
                selected = nodes[active]
                nodes[active] = np.where(
                    x[rows[active], feature[selected]] <= threshold[selected],
                    left[selected],
                    right[selected],
                )
            logits += model["learning_rate"] * leaf[nodes]
    else:
        raise ValueError("Unknown guitar event classifier family")
    return 1 / (1 + np.exp(-np.clip(logits, -700, 700)))
