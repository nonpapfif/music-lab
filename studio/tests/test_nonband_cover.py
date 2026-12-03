"""Regression tests for non-band attribution and the physical shared staff."""

import json
from copy import deepcopy
from pathlib import Path
from xml.etree import ElementTree as ET

from arrangement.allocation import arrange, parts
from arrangement.domain import Record
from arrangement.engine import render_arrangement
from arrangement.nonband_cover import additional_source
from arrangement.percussion_parts import performed_bars
from arrangement.score.export import cue_sheet
from arrangement.score.notation import score_xml

ROOT = Path(__file__).resolve().parents[1]


def live_profile(*instruments: str) -> Record:
    profile = json.loads((ROOT / "profiles/band-live.json").read_text())
    if instruments:
        profile["players"] = [p for p in profile["players"] if p["instrument"] in instruments]
    return profile


def phrase(
    name: str,
    instrument: str,
    role: str,
    notes: list[list[int]],
    bar: int = 1,
    holds: list[list[int]] | None = None,
) -> Record:
    return {
        "id": name,
        "instrument": instrument,
        "role": role,
        "bar": bar,
        "cells": notes,
        "continuations": holds or [[] for _ in notes],
        "level": 2,
        "required": True,
    }


def passage(*phrases: Record) -> Record:
    return {"title": "Coverage", "tempo": 100, "phrases": list(phrases)}


def test_combines_additional_lines_without_displacing_core_or_creating_extra_players() -> None:
    roster = live_profile("keys")
    roster["players"][0]["alternates"] = []
    core = phrase("piano", "piano", "harmony", [[48, 60], [48], [52], [55]])
    strings = phrase(
        "strings",
        "strings",
        "harmony",
        [[67], [67], [69], [69]],
        holds=[[], [67], [], [69]],
    )
    brass = phrase("brass", "brass", "harmony", [[], [72], [], [74]])
    source = passage(strings, core, brass)
    original = deepcopy(source)
    baseline = arrange(passage(core), roster)[0]
    rows = {r["phrase"]: r for r in arrange(source, roster)}
    assert source == original
    for field in ("cells", "technique", "continuations", "player", "instrument"):
        assert rows["piano"][field] == baseline[field]
    assert rows["strings"]["status"] == rows["brass"]["status"] == "assigned"
    assert len({r["player"] for r in rows.values()}) == 1
    combined = performed_bars(list(rows.values()))[("Keys", 1)]
    assert combined["cells"] == [[48, 60, 67], [48, 67, 72], [52, 69], [55, 69, 74]]
    assert combined["continuations"] == [[], [67], [], [69]]
    for cell, shape in zip(combined["cells"], combined["technique"]):
        assert sorted(n for hand in shape["hands"] for n in hand) == cell
        assert all(len(hand) <= 5 for hand in shape["hands"])
    xml = ET.fromstring(
        score_xml(
            source["title"],
            100,
            list(parts(source, roster, list(rows.values()))),
            list(rows.values()),
            source,
        )
    )
    words = " ".join(n.text or "" for n in xml.findall(".//words"))
    assert "strings (piano" in words and "brass (piano" in words
    cues = cue_sheet(source, list(rows.values()))
    assert "Non-band source coverage" in cues
    assert "strings" in cues and "brass" in cues and "piano" in cues


def test_cover_does_not_use_bass_or_lead_voice_and_does_not_invent_unpitched_notes() -> None:
    roster = live_profile("vocals", "bass", "drums")
    source = passage(
        phrase("lead", "vocals", "melody", [[65]] * 4),
        phrase("bass", "bass", "bass", [[36]] * 4),
        phrase("horn", "brass", "pulse", [[72]] * 4),
        phrase("choir", "backing vocals", "backing", [[67]] * 4),
        {**phrase("fx", "sound effects", "harmony", []), "cells": None},
    )
    rows = {r["phrase"]: r for r in arrange(source, roster)}
    assert rows["lead"]["player"] == "Vocals"
    assert rows["bass"]["player"] == "Bass"
    assert rows["horn"]["player"] is None and rows["choir"]["player"] is None
    assert rows["fx"]["status"] == "missing_evidence"
    assert rows["fx"]["cover_role"] == "unresolved sound"


def test_single_synth_sound_and_string_range() -> None:
    roster = live_profile("keys")
    player = roster["players"][0]
    player.update(player["alternates"][0])
    player["alternates"] = []
    source = passage(
        phrase("pad", "strings", "harmony", [[60]] * 4, holds=[[], [60], [60], [60]]),
        {**phrase("horn", "brass", "harmony", [[65]] * 4), "required": False},
    )
    rows = {r["phrase"]: r for r in arrange(source, roster)}
    assert rows["pad"]["cover_sound"] == "string ensemble"
    assert rows["horn"]["status"] != "assigned"

    roster = live_profile("guitar")
    roster["players"][0]["alternates"] = []
    roster["players"][0]["range"] = [40, 96]
    row = arrange(passage(phrase("flute", "woodwind", "melody", [[88]] * 4)), roster)[0]
    assert row["instrument"] == "guitar"
    assert all(c[0] % 12 == 88 % 12 for c in row["cells"])
    assert all(fret <= 21 for s in row["technique"] for _, fret in s["string_fret"])


def test_same_synth_source_keeps_sustain_at_bar_boundary() -> None:
    roster = live_profile("keys")
    player = roster["players"][0]
    player.update(player["alternates"][0])
    player["alternates"] = []
    source = passage(
        phrase("strings-1", "strings", "harmony", [[60]] * 4, holds=[[], [60], [60], [60]]),
        phrase("strings-2", "strings", "harmony", [[60]] * 4, bar=2, holds=[[60]] * 4),
    )
    rows = arrange(source, roster)
    assert rows[1]["continuations"][0] == [60]
    assert rows[1]["cover_sound"] == rows[0]["cover_sound"]


def test_render_shared_guitar_tab_and_backing_source(tmp_path: Path) -> None:
    roster = live_profile("guitar", "vocals")
    roster["players"][1]["alternates"] = []
    source = passage(
        phrase("lead", "vocals", "melody", [[72]] * 4),
        phrase("riff", "guitar", "pulse", [[52], [], [52], []]),
        phrase("horn", "brass", "harmony", [[64], [], [], [67]]),
        {**phrase("backing", "backing vocals", "backing", [[], [69], [], []]), "required": False},
    )
    review = render_arrangement(source, roster, tmp_path)
    rows = {r["phrase"]: r for r in review["decisions"]}
    assert rows["lead"]["player"] == "Vocals"
    assert rows["horn"]["instrument"] == "guitar"
    assert rows["backing"]["instrument"] == "guitar"
    assert (tmp_path / "parts/P2.tab.pdf").stat().st_size > 0
    xml = ET.parse(tmp_path / "parts/P2.tab.musicxml")
    assert xml.findall(".//technical/fret")
    assert "backing vocals" in (tmp_path / "cues.md").read_text()


def test_core_chord_cannot_use_frets_above_21_in_live_profile() -> None:
    roster = live_profile("guitar")
    roster["players"][0]["alternates"] = []
    chord = [59, 62, 68, 69, 84]
    source = passage(phrase("original guitar chord", "guitar", "harmony", [chord, [], [], []]))
    legacy = arrange(source, {**roster, "cover_non_band": False})[0]
    assert any(fret > 21 for _, fret in legacy["technique"][0]["string_fret"])
    row = arrange(source, roster)[0]
    assert row["cells"][0][0] == min(chord) and max(row["cells"][0]) == max(chord)
    assert len(row["cells"][0]) == len(chord) - 1
    assert "chord reduced to fit the 21-fret guitar" in row["changes"]
    assert all(f <= 21 for _, f in row["technique"][0]["string_fret"])


def test_named_core_guitar_and_synth_lead_are_not_extra_sources() -> None:
    for name in ("lead guitar", "rhythm guitar", "synth lead"):
        assert not additional_source(phrase("core", name, "hook", [[65]] * 4))
    assert additional_source(phrase("extra", "synth pad", "harmony", [[65]] * 4))
