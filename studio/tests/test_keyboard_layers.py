"""Core keyboard alias classification and shared keyboard layers."""

import json
from pathlib import Path

import pytest

from arrangement.allocation import EnsembleState, arrange, source_rests
from arrangement.domain import Performer, Record, performing_parts
from arrangement.keyboard_layers import layer_family, layer_options, refit_keyboard_rows
from arrangement.nonband_cover import additional_source
from arrangement.percussion_parts import performed_bars
from arrangement.score.clock import ScoreClock
from research.arrangement_cover.evaluate import playability_violations

ROOT = Path(__file__).resolve().parents[1]


def live_profile() -> Record:
    profile = json.loads((ROOT / "profiles/band-live.json").read_text())
    profile["share_keyboard_layers"] = True
    return profile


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
        ("keyboard", "keys", "keys"),
        ("keyboards", "keys", "keys"),
        ("electric-piano", "keys", "keys"),
        ("digital-piano", "keys", "keys"),
        ("organ", "keys", "keys"),
        ("harpsichord", "keys", "keys"),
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
    assert not additional_source(layer, share_layers=True)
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


def test_layer_policy_is_opt_in() -> None:
    profile = live_profile()
    profile["players"] = [p for p in profile["players"] if p["id"] == "Keys"]
    profile["players"][0]["alternates"] = []
    source = passage(
        phrase("first", "keys", "harmony", [[55]] * 4),
        phrase("second", "keys", "harmony", [[67]] * 4),
    )
    assert all(row.get("shared_layers") for row in arrange(source, profile))
    profile["share_keyboard_layers"] = False
    explicit_off = arrange(source, profile)
    del profile["share_keyboard_layers"]
    assert arrange(source, profile) == explicit_off
    assert sum(row["status"] == "assigned" for row in explicit_off) == 1
    assert not any(row.get("shared_layers") for row in explicit_off)
    profile["share_keyboard_layers"] = "true"
    with pytest.raises(TypeError, match="share_keyboard_layers"):
        arrange(source, profile)


@pytest.mark.parametrize("label", ["keys", "digital-piano"])
def test_layer_admission_respects_stock_protected_rests(label: str) -> None:
    source = passage(
        phrase("keys-rest", label, "harmony", [[]] * 4),
        phrase("synth-rest", "synth", "harmony", [[]] * 4),
        phrase("gtr1", "guitar_1", "harmony", [[48, 55, 59, 64, 67]] * 4),
        phrase("gtr2", "guitar_2", "harmony", [[50, 57, 61, 66, 69]] * 4),
    )
    rows = arrange(source, live_profile())
    assert all(row["instrument"] not in {"keys", "synth"} for row in rows)
    assert sum(row["status"] == "assigned" for row in rows) == 1


@pytest.mark.parametrize("edited", [False, True])
def test_layer_admission_keeps_primary_skill_reductions(edited: bool) -> None:
    profile = live_profile()
    profile["players"] = [p for p in profile["players"] if p["id"] == "Keys"]
    profile["players"][0]["alternates"] = []
    fast = phrase("fast", "digital-piano", "harmony", [[60, 64, 67, 71]] * 16)
    fast.update(level=5, difficulty_evidence={"attacks": 16, "attacks_per_second": 8.0})
    if edited:
        fast["musician_edited_steps"] = [1]
    anchor = phrase("anchor", "keys", "harmony", [[48]] * 16)
    anchor.update(importance=100, continuations=[[], *([[48]] * 15)])
    alone = arrange({**passage(fast), "steps_per_beat": 4, "tempo": 120}, profile)[0]
    rows = arrange({**passage(anchor, fast), "steps_per_beat": 4, "tempo": 120}, profile)
    guest = next(row for row in rows if row["phrase"] == "fast")
    assert guest["status"] == "assigned" and guest.get("shared_layers")
    assert sum(bool(cell) for cell in alone["cells"]) == 4
    assert all(
        {n % 12 for n in cell} <= {n % 12 for n in allowed}
        for cell, allowed in zip(guest["cells"], alone["cells"])
    )
    assert "secondary attacks removed" in guest["changes"]
    # The advisory whole-song candidates must use the same reductions as the final pass.
    roster = [Performer.from_record(p) for p in performing_parts(profile)]
    source = {**passage(anchor, fast), "steps_per_beat": 4, "tempo": 120}
    rests = source_rests(source["phrases"], share_layers=True)
    options = [
        EnsembleState().candidates(p, roster, 4, rests, share_layers=True)
        for p in source["phrases"]
    ]
    layers = layer_options(source["phrases"], options, ScoreClock.from_source(source, 1))
    guest_choices = [c for index, _, c in layers if index == 1]
    assert guest_choices
    for choice in guest_choices:
        assert all(
            {n % 12 for n in cell} <= {n % 12 for n in allowed}
            for cell, allowed in zip(choice.cells, alone["cells"])
        )


def test_refit_does_not_restore_numbered_player_rests() -> None:
    profile = live_profile()
    profile["players"] = [p for p in profile["players"] if p["id"] == "Keys"]
    profile["players"][0].update(id="Keys 2", alternates=[])
    main = phrase("main", "keys_1", "harmony", [[60], [62], [64], [65]])
    rest = phrase("rest", "digital-piano_2", "harmony", [[67], [], [67], []])
    rest["required"] = False
    rows = arrange(passage(main, rest), profile)
    assert rows[0]["status"] == "assigned"
    assert rows[0]["cells"] == [[60], [], [64], []]
    assert "source instrument rest preserved" in rows[0]["changes"]
    assert performed_bars(rows)["Keys 2", 1]["cells"][1::2] == [[], []]


@pytest.mark.parametrize("label", ["digital-piano", "organ", "piano", "keyboard"])
def test_competing_aliases_keep_identical_assignment_and_numbered_rests(label: str) -> None:
    source = passage(
        phrase("first", "keys", "harmony", [[60]] * 4),
        phrase("second", "keys", "harmony", [[67]] * 4),
    )
    profile = live_profile()
    canonical = arrange(source, profile)
    source["phrases"][0]["instrument"] = label
    alias = arrange(source, profile)
    alias[0]["source_instrument"] = "keys"
    assert alias == canonical
    assert source_rests(
        [phrase("line", f"{label}_2", "harmony", [[], [60], [], [60]])],
        share_layers=True,
    ) == {"keys": {0, 2}, "keys 2": {0, 2}}


def refitted_bars(incoming: bool) -> tuple[Record, Record]:
    held = [67] if incoming else [48]
    chord = [48, 64, 79]
    a = phrase("a", "keys", "harmony", [[], [], [], held if incoming else chord])
    b = phrase("b", "keys", "harmony", [held, [], chord if incoming else [], []])
    b.update(bar=2, continuations=[held, [], [], []])
    first, second = arrange(passage(a, b), live_profile())
    return first, second


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Refit discards the incoming G4 tie")
def test_refitting_a_later_chord_does_not_reattack_a_held_key() -> None:
    first, second = refitted_bars(incoming=True)
    assert first["cells"][-1] == second["cells"][0] == [67]
    assert first["technique"][-1] == second["technique"][0]
    assert second["continuations"][0] == [67]


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="Refit leaves a stale outgoing C3 tie"
)
def test_refitted_chord_cannot_tie_a_note_that_no_longer_sounds() -> None:
    first, second = refitted_bars(incoming=False)
    assert set(second["continuations"][0]) <= set(first["cells"][-1])
