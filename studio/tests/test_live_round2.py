from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from research.fetch_slakh_live import RATE, choose_window, keyboard
from research.live_round2 import (
    METRICS,
    candidates,
    choose_confirmation_blend,
    choose_guitar,
    load_manifest,
    paired,
    passes_test,
    weighted,
)
from research.separation_benchmark import dump


def test_window_requires_guitar_and_keyboard_activity() -> None:
    guitar = np.r_[np.zeros(RATE * 15), np.full(RATE * 15, 0.02)]
    keys = np.full(RATE * 30, 0.02)
    synth = np.zeros(RATE * 30)
    stems = {"guitar": guitar, "keys": keys, "synth": synth}
    assert choose_window(stems, False) == (RATE * 15, RATE * 30)
    assert choose_window(stems, True) is None
    assert keyboard("Synth Pad") and keyboard("Organ") and keyboard("Piano")
    assert not keyboard("Guitar")


def test_blends_match_delivery_and_subtype_sum() -> None:
    left = np.array([[2.0, 2.0], [-1.0, -1.0]])
    right = np.array([[0.2, 0.2], [0.5, 0.5]])
    sw = {name: left for name in ("guitar", "piano", "other")}
    mega = {
        name: right
        for name in (
            "guitar",
            "keys",
            "piano",
            "synth",
            "organ",
            "acoustic-guitar",
            "electric-guitar",
        )
    }
    estimates = candidates(sw, mega)
    np.testing.assert_allclose(estimates["guitar"]["sw"], left * 0.49)
    np.testing.assert_allclose(estimates["guitar"]["mega-subtypes"], right * 2 * 0.98)
    np.testing.assert_allclose(estimates["guitar"]["sw-subtypes-75"], weighted(left, 2 * right, 75))
    np.testing.assert_allclose(estimates["keys"]["sw-mega-50"], (left * 0.49 + right) * 0.5)


def rows(differences: list[float], target: str = "guitar") -> list[dict[str, Any]]:
    return [
        {
            "track": f"Track{i}",
            "scores": {
                target: {
                    "sw": {metric: 0.0 for metric in METRICS},
                    "trial": {metric: value for metric in METRICS},
                }
            },
        }
        for i, value in enumerate(differences)
    ]


def test_pairing_keeps_tracks_and_ties() -> None:
    result = paired(rows([2.0, 1.0, -1.0, 0.0]), "guitar", "trial", "si_sdr_db")
    assert result["n"] == 4
    assert result["wins"] == 2 and result["losses"] == 1 and result["ties"] == 1
    assert result["mean_delta_db"] == 0.5
    assert result["median_delta_db"] == 0.5
    assert result["sign_p_two_sided"] == 1.0
    assert result["per_item_delta_db"] == {
        "Track0": 2.0,
        "Track1": 1.0,
        "Track2": -1.0,
        "Track3": 0.0,
    }


def test_tuning_rejects_incomplete_candidate() -> None:
    complete = paired(rows([1.0] * 8), "guitar", "trial", "si_sdr_db")
    partial = paired(rows([10.0] * 7), "guitar", "trial", "si_sdr_db")
    summary = {
        "guitar": {
            "complete": {metric: complete for metric in METRICS},
            "partial": {metric: partial for metric in METRICS},
        }
    }
    assert choose_guitar(summary) == "complete"


def test_confirmation_uses_validation_only_and_small_active_sdr_margin() -> None:
    positive = paired(rows([2.0] * 8), "guitar", "trial", "si_sdr_db")
    near_zero = {**positive, "mean_delta_db": -0.05}
    below_margin = {**positive, "mean_delta_db": -0.15}
    higher = {**positive, "mean_delta_db": 4.0}
    summary = {
        "guitar": {
            "sw-subtypes-50": {
                "si_sdr_db": positive,
                "active_sdr_db": near_zero,
            },
            "sw-subtypes-75": {
                "si_sdr_db": higher,
                "active_sdr_db": below_margin,
            },
            "cleanup-pre-sw": {
                "si_sdr_db": higher,
                "active_sdr_db": positive,
            },
        }
    }
    assert choose_confirmation_blend(summary) == "sw-subtypes-50"


def test_acceptance_checks_keys_strata() -> None:
    positive = paired(rows([1.0] * 24), "guitar", "trial", "si_sdr_db")
    negative = {**positive, "mean_delta_db": -1.0}
    model = {"trial": {metric: positive for metric in METRICS}}
    summary = {"keys": model, "guitar": model}
    strata = {
        "synth": {"keys": model},
        "no-synth": {"keys": {"trial": {metric: negative for metric in METRICS}}},
    }
    assert passes_test(summary, strata, "guitar", "trial")
    assert not passes_test(summary, strata, "keys", "trial")
    assert not passes_test(summary, strata, "guitar", "sw")
    assert not passes_test(summary, strata, "guitar", "trial", expected_n=32)


def test_larger_frozen_confirmation_is_balanced(tmp_path: Path) -> None:
    manifest = {
        "expected_test_tracks": 32,
        "tracks": [
            {
                "track": f"Track{i}",
                "split": "test",
                "codec": "aac" if i % 4 < 2 else "opus",
                "synth_active": i % 2 == 0,
            }
            for i in range(32)
        ],
    }
    dump(tmp_path / "frozen-dataset.json", manifest)
    assert load_manifest(tmp_path, confirmation=True) == manifest
    with pytest.raises(ValueError, match="Expected exactly 8 frozen validation tracks"):
        load_manifest(tmp_path)


def test_frozen_set_rejects_duplicate_ids(tmp_path: Path) -> None:
    manifest: dict[str, Any] = {
        "tracks": [
            {
                "track": f"Track{i}",
                "split": split,
                "codec": "aac" if i % 4 < 2 else "opus",
                "synth_active": i % 2 == 0,
            }
            for split, count in (("validation", 8), ("test", 24))
            for i in range(count)
        ]
    }
    dump(tmp_path / "frozen-dataset.json", manifest)
    with pytest.raises(ValueError, match="overlap"):
        load_manifest(tmp_path)
    for row in manifest["tracks"]:
        row["track"] += row["split"]
    dump(tmp_path / "frozen-dataset.json", manifest)
    assert load_manifest(tmp_path) == manifest
