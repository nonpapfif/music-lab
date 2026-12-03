"""Metric and interval controls for the optional public key benchmark."""

import pytest

from research.key_accuracy import score
from research.key_region_accuracy import duration_scores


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
