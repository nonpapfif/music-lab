"""Tests for the specifically opt-in guitar comfort experiment."""

from copy import deepcopy

from arrangement.guitar_fingering import Cell, width
from research.guitar_grip_policy import (
    Grip,
    State,
    candidate,
    options,
    power_penalty,
    refine_run,
    stretch_mm,
)
from research.guitar_grips import geometry, paired, xml_geometry


def test_wide_grip_can_narrow_without_losing_tied_notes() -> None:
    # C4/E4: D/10 and B/5, or G/5 and B/5.
    shape = ((4, 10), (2, 5))
    cells = [
        Cell((60, 64), (), shape, {}),
        Cell((60, 64), (60, 64), shape, {}),
    ]
    path = refine_run([Grip(c, 21, 5, False, True, {}, i) for i, c in enumerate(cells)])
    assert len(path) == 2
    assert path[0] == path[1]
    assert path[0].notes == cells[0].notes
    assert width(path[0].shape) <= 2


def test_octave_omission_only_if_unheld_dense_power_family_and_no_compact_full_shape() -> None:
    notes = (40, 47, 52, 71)
    shape = ((6, 0), (5, 2), (4, 2), (1, 7))
    grip = Grip(Cell(notes, (), shape, {}), 21, 5, True, True, {}, 0)
    path = refine_run([grip])
    assert path == [State((40, 52, 71), ((6, 0), (5, 7), (1, 7)))]
    assert all(s.notes == notes for s in options(grip, (47,), True))
    grip.cell.held = (47,)
    assert all(s.notes == notes for s in options(grip, (), True))
    grip.cell.held = ()
    grip.rhythm = False
    assert all(s.notes == notes for s in options(grip, (), True))
    grip.rhythm = True
    grip.cell.pinned = True
    assert options(grip, (), True) == [grip.original]


def test_geometry_excludes_open_strings_and_breaks_jumps_on_rests() -> None:
    assert stretch_mm(((6, 1), (5, 4))) > stretch_mm(((6, 12), (5, 15)))
    assert stretch_mm(((6, 0), (5, 7))) == 0
    row, next_pos = geometry([((6, 2), (5, 5)), ((6, 9),), (), ((6, 1),)])
    assert (row["wide"], row["large_jumps"], row["jump_sum"], next_pos) == (1, 1, 7, 1)
    assert power_penalty(State((48, 55), ((6, 8), (5, 10)))) == 0
    assert power_penalty(State((48, 55), ((5, 3), (3, 0)))) > 0


def test_saved_rows_keep_source_ledger_and_protect_shared_staff() -> None:
    notes = [40, 47, 52, 71]
    cells = [notes, [], [], []]
    source = {"tempo": 120, "phrases": [{"id": "g", "bar": 1, "cells": cells}]}
    profile = {
        "players": [
            {
                "id": "G",
                "instrument": "guitar",
                "roles": ["pulse"],
                "range": [40, 85],
                "level": 3,
                "polyphony": 5,
                "simplify": True,
                "model": "Fender Miyavi Telecaster",
            }
        ]
    }
    row = {
        "phrase": "g",
        "bar": 1,
        "status": "assigned",
        "player": "G",
        "base_role": "pulse",
        "source_instrument": "guitar",
        "instrument": "guitar",
        "cells": cells,
        "source_cells": cells,
        "continuations": [[], [], [], []],
        "technique": [
            {"string_fret": [[6, 0], [5, 2], [4, 2], [1, 7]]},
            *[{"string_fret": []} for _ in range(3)],
        ],
        "changes": [],
    }
    original = deepcopy(row)
    refined = candidate(source, profile, [row])[0]
    assert row == original
    assert refined["source_cells"] == cells
    assert refined["cells"][0] == [40, 52, 71]
    assert refined["changes"]
    row["cover_performance"] = {
        "cells": cells,
        "technique": row["technique"],
        "continuations": row["continuations"],
    }
    assert candidate(source, profile, [row]) == [row]


def test_xml_onset_groups_and_undefined_pair_accounting() -> None:
    xml = b"""<score-partwise><part id="G"><measure number="1">
      <note><duration>2</duration><notations><technical><string>5</string><fret>2</fret>
      </technical></notations></note>
      <note><chord/><duration>2</duration><notations><technical><string>4</string><fret>5</fret>
      </technical></notations></note><note><rest/><duration>2</duration></note>
      </measure><measure number="2"><note><duration>2</duration><notations>
      <technical><string>5</string><fret>11</fret></technical>
      </notations></note></measure></part></score-partwise>"""
    rows = xml_geometry(xml)
    assert rows[0]["wide"] == 1
    assert rows[1]["transitions"] == 0
    summary = paired(
        [{"p": {"base": {"m": None}, "candidate": {"m": 0.2}}}],
        "p",
        "m",
    )
    assert summary == {"n": 0, "undefined_base": 1, "undefined_candidate": 0}
