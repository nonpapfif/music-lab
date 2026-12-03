"""Opt-in real-recording family adaptation; numeric heads are unchanged."""

from __future__ import annotations

from typing import Any

import numpy as np

FAMILIES = ("drive", "modulation", "delay", "reverb")


def family_vector(vector: list[float], extra: list[float], mode: str) -> np.ndarray:
    x = np.asarray(vector+extra, dtype=float)
    if mode == "raw":
        return x
    if mode != "shape":
        raise ValueError(f"Unknown family representation: {mode}")
    # Remove the clip's broad spectral envelope, retaining local shape/dynamics.
    indices = 8+3*np.arange(12)
    values = x[indices]
    axis = np.arange(len(indices), dtype=float)
    axis -= axis.mean()
    x[indices] = values-values.mean()-axis*float(axis@values)/float(axis@axis)
    x[len(vector)-1] = 0.  # v2 spectral tilt, redundant with the broad envelope
    return x


def representation(raw: np.ndarray, model: dict[str, Any]) -> np.ndarray:
    x = np.clip((raw-model["mean"])/model["scale"], -8, 8)
    if model["representation"] == "ridge":
        return np.asarray(x)
    if model["representation"] != "kernel":
        raise ValueError("Unknown family model representation")
    centers = np.asarray(model["centers"])
    distance = np.mean((centers-x)**2, axis=1)
    return np.asarray(np.exp(-distance*model["gamma"]))


def adapted_families(vector: list[float], extra: list[float], old: dict[str, Any],
                     model: dict[str, Any]) -> tuple[dict[str, Any], float, bool]:
    """Change family/subtype hypotheses only for positively routed note-like recordings."""
    if model["version"] != 1:
        raise ValueError("Unsupported real family model")
    x = representation(family_vector(vector, extra, model["input"]), model)
    z = np.r_[1., x]
    gate = float(z@np.asarray(model["gate_weights"]))
    if gate < model["threshold"]:
        return old, gate, False
    result = dict(old)
    if model["class_mode"] == "single":
        label = model["single_classes"][int(np.argmax(z@np.asarray(model["single_weights"])))]
        active = {f: label == f for f in FAMILIES}
    elif model["class_mode"] == "independent":
        active = {f: bool(z@np.asarray(model["family_weights"][f]) >= .5) for f in FAMILIES}
    else:
        raise ValueError("Unknown real family class mode")
    for f in FAMILIES:
        result[f"presence_{f}"] = "on" if active[f] else "none"
        if active[f]:
            subtype = model["subtypes"][f]
            result[f] = subtype["classes"][int(np.argmax(z@np.asarray(subtype["weights"])))]
        else:
            result[f] = "none"
    return result, gate, True
