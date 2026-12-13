"""Regression coverage for position-aware bass TAB assignment."""

from copy import deepcopy
from unittest.mock import patch

from arrangement.allocation import arrange
from arrangement.bass_fingering import TUNING, Cell, Weights, optimize, shapes
from arrangement.domain import Record

# Product strings: 1 = G ... 4 = low E.
OPEN = {4: TUNING[0], 3: TUNING[1], 2: TUNING[2], 1: TUNING[3]}


def sounding(shape: tuple[tuple[int, int], ...]) -> list[int]:
    return [OPEN[s] + f for s, f in shape]


def line(pitches: list[int], rest: float = 0.0) -> list[Cell]:
    return [Cell((p,), (), (), rest) for p in pitches]


def test_shapes_keep_pitch_distinct_strings_and_limits() -> None:
    for shape in shapes((33, 40), 5, 24):
        assert sounding(shape) == [33, 40]
        assert len({s for s, _ in shape}) == 2
    assert shapes((28,), 5, 24) == (((4, 0),),)
    assert not shapes((27,), 5, 24)
    assert not shapes((28, 28, 33, 38, 43), 5, 24)


def test_line_stays_in_one_hand_position() -> None:
    # A minor pentatonic box at the fifth fret, as human bass lines in IDMT usually play it.
    pitches = [33, 36, 38, 40, 43, 45, 43, 40]
    path = optimize(line(pitches), 5, 24)
    assert [sounding(s)[0] for s in path] == pitches
    frets = [f for shape in path for _, f in shape]
    assert max(frets) - min(frets) <= 3
    assert 0 not in frets


def test_tie_keeps_string_and_fret_and_pinned_cell_is_unchanged() -> None:
    cells = [
        Cell((33,), (), ((3, 0),), pinned=True),
        Cell((33,), (33,), ((3, 0),)),
        Cell((40,), (), ((3, 7),)),
    ]
    path = optimize(cells, 5, 24)
    assert path[0] == path[1] == ((3, 0),)
    assert sounding(path[2]) == [40]


def test_long_rest_allows_a_position_shift() -> None:
    weights = Weights()
    near = optimize([Cell((33,), (), ()), Cell((50,), (), (), 0.0)], 5, 24, weights)
    far = optimize([Cell((33,), (), ()), Cell((50,), (), (), 4.0)], 5, 24, weights)
    assert sounding(near[1]) == sounding(far[1]) == [50]
    assert all(f <= 24 for shape in near + far for _, f in shape)


def profile() -> Record:
    return {
        "name": "Live",
        "players": [
            {
                "id": "Bass",
                "instrument": "bass",
                "roles": ["bass", "pulse"],
                "level": 3,
                "range": [28, 67],
                "polyphony": 2,
                "simplify": True,
            }
        ],
    }


def phrase(name: str, cells: list[list[int]], holds: list[list[int]], bar: int) -> Record:
    return {
        "id": name,
        "instrument": "bass",
        "role": "bass",
        "level": 2,
        "required": True,
        "cells": cells,
        "continuations": holds,
        "bar": bar,
    }


def test_arrange_changes_only_bass_positions() -> None:
    first = phrase("bass-1", [[33], [36], [38], [40]], [[], [], [], []], 1)
    second = phrase("bass-2", [[43], [43], [], [45]], [[], [43], [], []], 2)
    source = {"title": "Bass line", "tempo": 120, "phrases": [first, second]}
    original = deepcopy(source)
    with patch("arrangement.allocation.assign_bass_positions"):
        base = arrange(source, profile())
    result = arrange(source, profile())
    assert source == original
    assert [{k: v for k, v in r.items() if k != "technique"} for r in base] == [
        {k: v for k, v in r.items() if k != "technique"} for r in result
    ]
    for row in result:
        for notes, technique in zip(row["cells"], row["technique"]):
            assert sounding(tuple(map(tuple, technique["string_fret"]))) == notes
    # Master places the low A on the open string; the refined path stays fretted.
    assert base[0]["technique"][0]["string_fret"] == [[3, 0]]
    assert result[0]["technique"][0]["string_fret"] == [[4, 5]]
    tied = result[1]["technique"]
    assert tied[0]["string_fret"] == tied[1]["string_fret"]


def test_impossible_low_double_stop_keeps_root_and_restarts_after_silence() -> None:
    low = phrase("low", [[28, 29], [28, 33], [], [28]], [[], [], [], []], 1)
    reply = phrase("answer", [[33], [], [38], []], [[], [], [], []], 3)
    source = {"title": "Low E", "tempo": 100, "phrases": [reply, low]}
    first, last = arrange(source, profile())
    assert first["cells"][:2] == [[28], [28, 33]]
    assert first["changes"] == ["chord reduced"]
    assert first["technique"][1]["string_fret"] == [[4, 0], [3, 0]]
    solo = arrange({**source, "phrases": [reply]}, profile())[0]
    assert last["technique"] == solo["technique"]
