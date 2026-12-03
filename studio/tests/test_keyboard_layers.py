"""Core keyboard alias classification and shared keyboard layers."""

import json
from pathlib import Path

import pytest

from arrangement.allocation import arrange
from arrangement.domain import Performer, Record, performing_parts
from arrangement.keyboard_layers import layer_family, refit_keyboard_rows
from arrangement.nonband_cover import additional_source
from arrangement.percussion_parts import performed_bars
from research.arrangement_cover.evaluate import playability_violations

ROOT = Path(__file__).resolve().parents[1]


def live_profile() -> Record:
    return json.loads((ROOT / "profiles/band-live.json").read_text())


def phrase(name: str, instrument: str, role: str, notes: list[list[int]]) -> Record:
    return {
        "id": name,
        "instrument": instrument,
        "role": role,
        "bar": 1,
        "cells": notes,
        "continuations": [[] for _ in notes],
        "level": 2,
        "required": True,
    }


def passage(*phrases: Record) -> Record:
    return {"title": "Layers", "tempo": 100, "phrases": list(phrases)}


@pytest.mark.parametrize(
    ("alias", "canonical", "instrument"),
    [
        ("keyboard", "piano", "keys"),
        ("keyboards", "piano", "keys"),
        ("electric-piano", "piano", "keys"),
        ("digital-piano", "piano", "keys"),
        ("organ", "piano", "keys"),
        ("harpsichord", "piano", "keys"),
        ("piano", "keys", "keys"),
        ("synthesiser", "synth", "synth"),
        ("synthesizer", "synth", "synth"),
        ("synth-lead", "synth", "synth"),
        ("synth-pad", "synth", "synth"),
    ],
)
def test_documented_keyboard_aliases_are_core(alias: str, canonical: str, instrument: str) -> None:
    roster = live_profile()
    layer = phrase("layer", alias, "harmony", [[60, 64, 67]] * 4)
    assert not additional_source(layer)
    source = passage(layer)
    row = arrange(source, roster)[0]
    assert row["source_instrument"] == alias
    assert row["instrument"] == instrument
    assert "cover_role" not in row and "cover_sound" not in row
    source["phrases"][0]["instrument"] = canonical
    assert {**row, "source_instrument": canonical} == arrange(source, roster)[0]


def test_non_band_sources_still_use_cover() -> None:
    assert additional_source(phrase("pad", "strings", "harmony", [[60]] * 4))
    assert layer_family(phrase("pad", "strings", "harmony", [[60]] * 4)) is None


def test_simultaneous_keyboard_parts_share_one_staff_and_keep_the_guitar() -> None:
    roster = live_profile()
    guitar = phrase("guitar", "guitar", "pulse", [[52, 59, 64], [], [52, 59, 64], []])
    piano = phrase("piano", "digital-piano", "harmony", [[48, 55], [], [48, 55], []])
    organ = phrase("organ", "organ", "harmony", [[72], [72], [74], [74]])
    source = passage(guitar, piano, organ)
    rows = {r["phrase"]: r for r in arrange(source, roster)}
    assert rows["guitar"]["status"] == "assigned"
    assert rows["guitar"]["instrument"] == "guitar"
    for name in ("piano", "organ"):
        assert rows[name]["status"] == "assigned"
        assert rows[name]["player"] == "Keys"
        assert "cover_role" not in rows[name] and "cover_sound" not in rows[name]
    staff = performed_bars(list(rows.values()))["Keys", 1]
    attacks = {(i, n) for i, cell in enumerate(staff["cells"]) for n in cell}
    assert {(0, 48), (0, 55), (0, 72), (2, 74)} <= attacks
    layered = [r for r in rows.values() if r.get("shared_layers")]
    assert layered and all(set(r["shared_layers"]) == {"piano", "organ"} for r in layered)
    assert playability_violations(source, roster, list(rows.values())) == []


def test_refit_keeps_more_source_attacks_within_physical_limits() -> None:
    roster = [Performer.from_record(p) for p in performing_parts(live_profile())]
    keys = next(p for p in roster if p.name == "Keys")
    notes = [[60 + (i % 4) * 2] for i in range(16)]
    source = {**passage(phrase("synth", "synth", "harmony", notes)), "steps_per_beat": 4}
    sparse = [cell if i % 4 == 0 else [] for i, cell in enumerate(notes)]
    row: Record = {
        "phrase": "synth",
        "bar": 1,
        "status": "assigned",
        "player": "Keys",
        "instrument": "keys",
        "_setup_index": keys.setups[0].index,
        "cells": sparse,
        "continuations": [[] for _ in sparse],
        "technique": [{"hands": [[], cell]} for cell in sparse],
        "changes": ["secondary attacks removed"],
    }
    refit_keyboard_rows(source, roster, [row])
    retained = sum(bool(cell) for cell in row["cells"])
    assert retained > 4
    assert all(set(cell) <= set(src) for cell, src in zip(row["cells"], notes))
    assert "keyboard part admitted by whole note spans" in row["changes"]
