import json
from pathlib import Path

from arrangement.playability import fret_assignment
from rearrange import arrange

PROFILE = json.loads((Path(__file__).parents[1] / "profiles/band-live.json").read_text())
TUNING = (64, 59, 55, 50, 45, 40)


def line(instrument: str, role: str, cells: list[list[int]]) -> dict:
    return {
        "id": instrument,
        "bar": 1,
        "role": role,
        "instrument": instrument,
        "level": 2,
        "required": True,
        "cells": cells,
    }


def rows() -> dict:
    source = {
        "title": "Voicings",
        "tempo": 100,
        "phrases": [
            line("guitar", "harmony", [[50, 64, 68, 71], [], [], []]),
            line("keys", "harmony", [[], [59, 62, 67], [36, 52, 55, 60], []]),
            line("bass", "bass", [[38], [35], [36], []]),
            line("vocals", "melody", [[68], [67], [64], []]),
            line("drums", "drums", [[36, 42], [38, 42], [36, 42], [38, 42]]),
        ],
    }
    return {r["phrase"]: r for r in arrange(source, PROFILE)}


def test_guitar_prefers_a_narrow_shape_with_the_same_notes() -> None:
    guitar = rows()["guitar"]
    shape = guitar["technique"][0]["string_fret"]
    frets = [f for _, f in shape if f]
    assert sorted(TUNING[s - 1] + f for s, f in shape) == guitar["cells"][0] == [50, 64, 68, 71]
    assert max(frets) - min(frets) <= 2


def test_keys_keep_a_one_hand_voicing_in_one_hand() -> None:
    keys = rows()["keys"]
    assert keys["cells"][1] == [59, 62, 67]
    assert keys["technique"][1]["hands"] == [[], [59, 62, 67]]
    assert keys["cells"][2] == [52, 55, 60]
    assert keys["technique"][2]["hands"] == [[52, 55, 60], []]


def test_search_order_is_unchanged_without_a_target_position() -> None:
    assert fret_assignment([50, 64, 68, 71], (40, 45, 50, 55, 59, 64), 5) == [
        [5, 5],
        [3, 9],
        [2, 9],
        [1, 7],
    ]
