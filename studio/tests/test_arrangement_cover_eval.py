"""Check the benchmark matching rule independently of the allocator."""

import pytest

from research.arrangement_cover.evaluate import match_count


@pytest.mark.parametrize(
    ("reference", "estimate", "expected"),
    [([0, 0.01], [0.02], 1), ([0, 0.1], [0.05, 0.15], 2), ([0], [0.051], 0)],
)
def test_onset_match_is_one_to_one(
    reference: list[float], estimate: list[float], expected: int
) -> None:
    assert match_count(reference, estimate, 0.05) == expected
