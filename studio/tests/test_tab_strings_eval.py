"""Verify benchmark matching and physical audit independently of product scores."""

import pytest

from research.tab_strings import assert_physical_nonregression, match, metrics


def test_match_is_one_to_one_without_using_tab_labels() -> None:
    ref = [
        {"pitch": 64, "start": 0.0, "end": 0.4, "string": 1, "fret": 0},
        {"pitch": 64, "start": 0.04, "end": 0.4, "string": 2, "fret": 5},
    ]
    pred = [{"pitch": 64, "start": 0.01, "end": 0.4, "string": 2, "fret": 5}]
    assert match(ref, pred) == [(0, 0)]
    result = metrics(ref, pred)
    assert result["conditional_exact"] == 0.0
    assert result["pitch_matches"] == 1


def test_physical_nonregression_checks_counts() -> None:
    assert_physical_nonregression({"stretch": 2}, {"stretch": 1})
    with pytest.raises(AssertionError, match="collisions"):
        assert_physical_nonregression({"collisions": 0}, {"collisions": 1})
