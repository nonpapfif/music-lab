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


def test_source_and_family_with_same_label_are_counted_once_each() -> None:
    from arrangement.allocation import arrange
    from research.arrangement_cover.evaluate import metrics
    from research.arrangement_cover.evaluate_audio import source_reference
    from tests.test_nonband_cover import live_profile, passage, phrase

    profile = live_profile("keys")
    profile["players"][0]["alternates"] = []
    notes = [[60], [], [], [], [62], *([[]] * 11)]
    source = passage(phrase("other", "other", "harmony", notes))
    source.update(
        steps_per_beat=4,
        timeline=[
            {
                "bar": 1,
                "start": 0.0,
                "end": 2.4,
                "cell_starts": [i * 0.15 for i in range(16)],
                "beats": [0.0, 0.6, 1.2, 1.8],
            }
        ],
    )
    result = metrics(
        {**source, "reference": source_reference(source)}, arrange(source, profile), profile
    )
    expected = {
        "reference": 2,
        "50ms_matches": 2,
        "estimated": 2,
        "grid_matches": 2,
        "transitions": 1,
        "matched_transitions": 1,
    }
    assert result["nonband"] == expected
    assert result["families"]["other"] == expected
    assert result["sources"]["other"] == expected
    assert "other" not in result
