"""Regression coverage for position-aware TAB assignment and audio evidence."""

from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from acoustic.guitar_string_evidence import MODEL_SHA256, project_scores, string_scores
from arrangement.allocation import arrange
from arrangement.domain import Record
from arrangement.guitar_fingering import (
    Cell,
    Weights,
    evidence_at,
    optimize,
    shapes,
    width,
)
from arrangement.playability import fretting_fingers


def make_phrase(name: str, cells: list[list[int]], holds: list[list[int]], bar: int) -> Record:
    return {
        "id": name,
        "instrument": "guitar",
        "role": "pulse",
        "level": 2,
        "required": True,
        "cells": cells,
        "continuations": holds,
        "bar": bar,
    }


def profile() -> Record:
    return {
        "name": "Live",
        "players": [
            {
                "id": "Guitar",
                "instrument": "guitar",
                "roles": ["pulse"],
                "level": 3,
                "range": [40, 85],
                "polyphony": 5,
                "simplify": True,
                "model": "Fender Miyavi Telecaster",
            }
        ],
    }


def test_audio_selects_same_pitch_on_another_string_and_does_not_change_pitch() -> None:
    # MIDI 64 may be the open high E, B/5, G/9, D/14, A/19.
    cell = Cell((64,), (), ((1, 0),), {64: [0.0, 0.0, 0.99, 0.0, 0.0, 0.0]})
    result = optimize([cell], 5, 21, True)
    assert result == [((3, 9),)]


def test_continuity_preserves_tie_and_avoids_collision() -> None:
    # The second chord needs the held E on the G string, not its open E.
    cells = [
        Cell((64,), (), ((2, 5),), {64: [0.0, 0.0, 0.99, 0.0, 0.0, 0.0]}),
        Cell((64, 68), (64,), ((2, 5), (1, 4)), {64: [0.0, 0.0, 0.99, 0.0, 0.0, 0.0]}),
        Cell((64,), (64,), ((2, 5),), {64: [0.99, 0, 0, 0, 0, 0]}),
    ]
    path = optimize(cells, 5, 21, True, Weights(audio=8))
    assert [s[0] for s in path] == [path[0][0]] * 3
    assert all(len({s for s, _ in shape}) == len(shape) for shape in path)
    assert all(width(shape) <= 5 for shape in path)


def test_physical_shape_limits_are_hard_constraints() -> None:
    tuning = (64, 59, 55, 50, 45, 40)
    for shape in shapes((45, 52, 57, 61, 64), 3, 21, True):
        assert len({s for s, _ in shape}) == 5
        assert all(0 <= f <= 21 for _, f in shape)
        assert width(shape) <= 3
        assert fretting_fingers([list(p) for p in shape]) <= 4
        assert tuple(tuning[s - 1] + f for s, f in shape) == (45, 52, 57, 61, 64)
    assert not shapes((88,), 5, 21, True)
    assert shapes((88,), 5, 24, True) == (((1, 24),),)


def test_pinned_shape_and_cross_bar_continuation() -> None:
    cells = [
        Cell((64,), (), ((2, 5),), {}, pinned=True),
        Cell((64,), (64,), ((2, 5),), {64: [1, 0, 0, 0, 0, 0]}),
    ]
    assert optimize(cells, 5, 21, True) == [((2, 5),)] * 2


def test_score_projection_and_invalid_or_edited_evidence() -> None:
    probabilities = np.zeros((20, 6, 21), np.float32)
    probabilities[:, 3, 10] = 0.8
    probabilities[:, 5, 1] = 0.1
    assert string_scores(probabilities, [64], 0, 0.1)[64] == [0.1, 0, 0.8, 0, 0, 0]
    phrase = make_phrase("guitar-1", [[64], [64], [], []], [[], [64], [], []], 1)
    timeline = [{"cell_starts": [0, 0.1, 0.2, 0.3], "end": 0.4}]
    project_scores([phrase], timeline, probabilities)
    assert evidence_at(phrase, 0) == {64: [0.1, 0, 0.8, 0, 0, 0]}
    phrase["musician_edited_steps"] = [0]
    assert evidence_at(phrase, 0) == {}
    phrase["guitar_string_evidence"]["scores"][1]["64"][2] = float("nan")
    assert evidence_at(phrase, 1) == {}


def test_arrange_uses_evidence_without_note_or_duration_changes_across_bars() -> None:
    score = {"64": [0, 0, 1, 0, 0, 0]}
    first = make_phrase("guitar-1", [[64]] * 4, [[], [64], [64], [64]], 1)
    second = make_phrase("guitar-2", [[64]] * 4, [[64]] * 4, 2)
    for phrase in (first, second):
        phrase["guitar_string_evidence"] = {"model_sha256": MODEL_SHA256, "scores": [score] * 4}
    source = {"title": "Tied guitar", "tempo": 120, "phrases": [first, second]}
    original = deepcopy(source)
    with patch("arrangement.allocation.assign_guitar_positions"):
        base = arrange(source, profile())
    result = arrange(source, profile())
    assert [{k: v for k, v in row.items() if k != "technique"} for row in base] == [
        {k: v for k, v in row.items() if k != "technique"} for row in result
    ]
    assert source == original
    assert all(s["string_fret"] == [[3, 9]] for r in result for s in r["technique"])
    assert all(s["string_fret"] == [[1, 0]] for r in base for s in r["technique"])


def test_missing_audio_assets_does_not_try_model(tmp_path: Path) -> None:
    from acoustic.guitar_string_evidence import add_string_evidence

    phrase = make_phrase("guitar-1", [[64]] * 4, [[], [], [], []], 1)
    with patch("acoustic.guitar_string_evidence.assets_root", return_value=tmp_path):
        add_string_evidence(tmp_path / "does-not-exist.wav", [phrase], [])
    assert "guitar_string_evidence" not in phrase


@pytest.mark.parametrize("fret", [21, 24])
def test_no_unsupported_model_fret_is_invented(fret: int) -> None:
    cell = Cell((64 + fret,), (), ((1, fret),), {64 + fret: [0, 0, 0, 0, 0, 0]})
    assert optimize([cell], 5, fret, True) == [((1, fret),)]


def test_isolated_open_string_without_audio_preserves_admitted_shape() -> None:
    cells = [
        Cell((64,), (), ((1, 0),), {}),
        Cell((64,), (64,), ((1, 0),), {}),
        Cell((), (), (), {}),
    ]
    assert optimize(cells, 5, 21, True) == [((1, 0),), ((1, 0),), ()]
    assert optimize(cells, 5, 21, True, Weights(audio=0)) == [((1, 0),), ((1, 0),), ()]


def test_repeated_open_position_passage_with_conflicting_audio_keeps_baseline() -> None:
    # The EGSet12 track 10 regression: repeated open G/B with low-fret
    # neighbors. Audio incorrectly favors D/5 and G/4.
    cells = [
        Cell((55,), (), ((3, 0),), {55: [0, 0, 0.01, 0.99, 0, 0]}),
        Cell((59,), (), ((2, 0),), {59: [0, 0.01, 0.99, 0, 0, 0]}),
        Cell((57,), (), ((3, 2),), {57: [0, 0, 0.01, 0.99, 0, 0]}),
    ] * 3
    expected = [c.baseline for c in cells]
    assert optimize(cells, 5, 21, True) == expected
    legacy = [Cell(c.notes, c.held, c.baseline, {}) for c in cells]
    assert optimize(legacy, 5, 21, True) == expected


def test_long_score_only_passage_preserves_existing_fret_assignment() -> None:
    cells = [
        Cell((64,), (), ((1, 0),), {}),
        Cell((66,), (), ((1, 2),), {}),
        Cell((69,), (), ((1, 5),), {}),
        Cell((71,), (), ((1, 7),), {}),
    ]
    assert optimize(cells, 5, 21, True) == [c.baseline for c in cells]


def test_string_confidence_cannot_extend_a_live_guitar_past_fret_21() -> None:
    weak = Cell((64,), (), ((1, 0),), {64: [0, 0, 0, 0, 0.04, 0]})
    high = Cell((85,), (), ((1, 21),), {85: [0, 1, 0, 0, 0, 0]})
    assert optimize([weak, high], 5, 21, True) == [((1, 0),), ((1, 21),)]


def test_truncated_or_extra_string_scores_cannot_create_notes() -> None:
    line = make_phrase("riff", [[64], []], [[], []], 1)
    line["guitar_string_evidence"] = {"model_sha256": MODEL_SHA256, "scores": [{}]}
    assert evidence_at(line, 1) == {}
    line["guitar_string_evidence"]["scores"].extend([{}, {"64": [1, 0, 0, 0, 0, 0]}])
    assert evidence_at(line, 2) == {}
