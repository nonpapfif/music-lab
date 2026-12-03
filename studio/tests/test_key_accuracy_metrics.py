"""Metric and interval controls for the optional public key benchmark."""

import numpy as np
import pytest

from acoustic.clock_features import Audio
from acoustic.key_estimation import PROFILES
from research.key_accuracy import score
from research.key_region_accuracy import duration_scores, labeled_regions


@pytest.mark.parametrize(
    ("estimate", "category", "weighted"),
    [
        ("C major", "exact", 1.0),
        ("G major", "fifth", 0.5),
        ("A minor", "relative", 0.3),
        ("C minor", "parallel", 0.2),
        ("F major", "other", 0.0),
        (None, "unclassified", 0.0),
    ],
)
def test_mirex_categories(estimate: str | None, category: str, weighted: float) -> None:
    pytest.importorskip("mir_eval")
    assert score("C major", estimate) == {"weighted": weighted, "error": category}


def test_region_scores_count_unclassified_time_and_modulation() -> None:
    pytest.importorskip("mir_eval")
    ref = [
        {"start": 0.0, "end": 10.0, "key": "C major"},
        {"start": 10.0, "end": 20.0, "key": "F# major"},
    ]
    est = [
        {"start": 0.0, "end": 5.0, "key": "C major"},
        {"start": 10.0, "end": 20.0, "key": "F# major"},
    ]
    assert duration_scores(ref, est) == {"weighted": 0.75, "exact": 0.75, "coverage": 0.75}


def test_historical_region_fallback_ignores_current_global_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x = np.zeros(5)

    def notes(audio: Audio, instrument: str, model: object) -> Audio:
        assert audio is x and instrument == "mix" and model is None
        return np.asarray(PROFILES["krumhansl"][0])

    monkeypatch.setattr("research.key_region_accuracy.baseline_notes", notes)
    source = {
        "timeline": [],
        "duration_seconds": 30.0,
        "key_candidate": "B major",
        "local_key_candidates": [],
    }
    assert labeled_regions(source, x) == [{"start": 0.0, "end": 30.0, "key": "C major"}]
    source["key_candidate"] = None
    assert labeled_regions(source, x) == [{"start": 0.0, "end": 30.0, "key": "C major"}]


def test_historical_local_region_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: object) -> Audio:
        raise AssertionError("A local region must not use the global fallback")

    monkeypatch.setattr("research.key_region_accuracy.baseline_notes", forbidden)
    source = {
        "timeline": [{"bar": 1, "start": 0.0, "end": 2.0}, {"bar": 2, "start": 2.0, "end": 4.0}],
        "duration_seconds": 4.0,
        "key_candidate": "B major",
        "local_key_candidates": [{"start_bar": 2, "end_bar": 2, "name": "A minor"}],
    }
    assert labeled_regions(source, np.zeros(5)) == [{"start": 2.0, "end": 4.0, "key": "A minor"}]
