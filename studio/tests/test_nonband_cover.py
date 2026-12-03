"""Regression tests for non-band attribution and the physical shared staff."""

import json
from copy import deepcopy
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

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


@pytest.mark.parametrize("cover", [None, False, True])
def test_core_chord_cannot_use_frets_above_21_in_live_profile(cover: bool | None) -> None:
    roster = live_profile("guitar")
    roster["players"][0]["alternates"] = []
    if cover is None:
        roster.pop("cover_non_band")
    else:
        roster["cover_non_band"] = cover
    chord = [59, 62, 68, 69, 84]
    source = passage(phrase("original guitar chord", "guitar", "harmony", [chord, [], [], []]))
    row = arrange(source, roster)[0]
    assert row["cells"][0][0] == min(chord) and max(row["cells"][0]) == max(chord)
    assert len(row["cells"][0]) == len(chord) - 1
    assert "chord reduced to fit the 21-fret guitar" in row["changes"]
    assert all(f <= 21 for _, f in row["technique"][0]["string_fret"])
    generic = deepcopy(roster)
    generic["players"][0].pop("model")
    generic.pop("cover_non_band", None)
    generic_row = arrange(source, generic)[0]
    assert any(fret > 21 for _, fret in generic_row["technique"][0]["string_fret"])


def test_legacy_live_profile_does_not_reduce_strict_guitar_chord() -> None:
    roster = live_profile("guitar")
    roster.pop("cover_non_band")
    roster["players"][0].update(alternates=[], simplify=False)
    source = passage(phrase("strict", "guitar", "harmony", [[59, 62, 68, 69, 84], [], [], []]))
    assert arrange(source, roster)[0]["status"] == "no_capable_player"


def test_named_guitar_folds_pitch_above_physical_reach_even_with_wider_profile_range() -> None:
    roster = live_profile("guitar")
    roster.pop("cover_non_band")
    player = roster["players"][0]
    player.update(alternates=[], range=[40, 88])
    source = passage(phrase("high", "guitar", "pulse", [[88], [], [], []]))
    row = arrange(source, roster)[0]
    assert row["cells"][0] == [76]
    assert "octave displacement" in row["changes"]
    player["simplify"] = False
    assert arrange(source, roster)[0]["status"] == "no_capable_player"
    player.pop("model")
    row = arrange(source, roster)[0]
    assert row["cells"][0] == [88]
    assert row["technique"][0]["string_fret"] == [[1, 24]]


@pytest.mark.parametrize("cover", [False, True])
def test_generic_guitar_keeps_24_fret_reach(cover: bool) -> None:
    roster = live_profile("guitar")
    roster["cover_non_band"] = cover
    player = roster["players"][0]
    player.pop("model")
    player.update(alternates=[], simplify=False, range=[40, 88])
    source = passage(phrase("high", "guitar", "harmony", [[83, 85], [], [], []]))
    row = arrange(source, roster)[0]
    assert row["cells"][0] == [83, 85]
    assert max(f for _, f in row["technique"][0]["string_fret"]) == 24


def test_legacy_live_guitar_tab_and_midi_use_repaired_shapes(tmp_path: Path) -> None:
    from research.score_loss import midi_attacks

    roster = live_profile("guitar")
    roster.pop("cover_non_band")
    roster["players"][0]["alternates"] = []
    cells = [[59, 62, 68, 69, 84]] * 4
    holds = [[], cells[0], [], cells[0]]
    source = passage(phrase("chord", "guitar", "harmony", cells, holds=holds))
    render_arrangement(source, roster, tmp_path)
    tab = ET.parse(tmp_path / "parts/P1.tab.musicxml")
    assert all(int(n.text or "0") <= 21 for n in tab.findall(".//technical/fret"))
    pitches = []
    for note in tab.findall(".//note"):
        pitch = note.find("pitch")
        if pitch is None or note.find("tie[@type='stop']") is not None:
            continue
        string = int(note.findtext("notations/technical/string", "0"))
        fret = int(note.findtext("notations/technical/fret", "0"))
        pitches.append((64, 59, 55, 50, 45, 40)[string - 1] + fret)
    actual = midi_attacks(tmp_path / "guide.mid")["Guitar / Keys"]
    assert pitches and sorted(pitches) == sorted(n.pitch for n in actual)


def test_named_core_guitar_and_synth_lead_are_not_extra_sources() -> None:
    for name in ("lead guitar", "rhythm guitar", "synth lead", "synth pad"):
        assert not additional_source(phrase("core", name, "hook", [[65]] * 4))
    assert additional_source(phrase("extra", "strings", "harmony", [[65]] * 4))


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
def test_named_keyboard_layers_are_core(alias: str, canonical: str, instrument: str) -> None:
    roster = live_profile()
    source = passage(phrase("layer", alias, "harmony", [[60, 64, 67]] * 4))
    row = arrange(source, roster)[0]
    assert row["source_instrument"] == alias
    assert row["instrument"] == instrument
    assert "cover_role" not in row and "cover_sound" not in row
    source["phrases"][0]["instrument"] = canonical
    assert {**row, "source_instrument": canonical} == arrange(source, roster)[0]


def test_required_backing_never_takes_lead_or_solo_lead_singer() -> None:
    lead = phrase("lead", "vocals", "melody", [[72], [74], [76], [74]])
    backing = phrase("backing", "backing vocals", "backing", [[60], [62], [64], [62]])
    for alternates in (True, False):
        roster = live_profile()
        if not alternates:
            for player in roster["players"]:
                player["alternates"] = []
        rows = {r["phrase"]: r for r in arrange(passage(lead, backing), roster)}
        assert rows["lead"]["player"] == "Vocals"
        assert rows["backing"]["instrument"] in {"guitar", "keys", "synth"}
        solo = arrange(passage(backing), roster)[0]
        assert solo["instrument"] in {"guitar", "keys", "synth"}
        assert solo["cover_sound"]


def test_declared_backing_only_singer_still_covers_backing() -> None:
    roster = live_profile()
    roster["players"].append(
        {**roster["players"][0], "id": "Backing vocalist", "roles": ["backing"]}
    )
    lead = phrase("lead", "vocals", "melody", [[72]] * 4)
    backing = phrase("backing", "backing vocals", "backing", [[65]] * 4)
    rows = {r["phrase"]: r for r in arrange(passage(lead, backing), roster)}
    assert rows["lead"]["player"] == "Vocals"
    assert rows["backing"]["player"] == "Backing vocalist"


def test_shared_guitar_never_requires_five_distinct_frets() -> None:
    from research.arrangement_cover.evaluate import playability_violations

    roster = live_profile("guitar")
    roster["players"][0]["alternates"] = []
    core = phrase("guitar", "guitar", "harmony", [[53, 56, 61]] * 4)
    strings = phrase("strings", "strings", "harmony", [[51, 68]] * 4)
    source = passage(core, strings)
    rows = arrange(source, roster)
    anchor = next(r for r in rows if r["phrase"] == "guitar")
    assert anchor["cells"] == core["cells"]
    combined = performed_bars(rows)[("Guitar / Keys", 1)]
    assert all(
        len({fret for _, fret in shape["string_fret"] if fret}) <= 4
        for shape in combined["technique"]
    )
    assert not playability_violations(source, roster, rows)

    # Independent validator must reject the exact illegal shape from the review,
    # even when its pitches, strings, fret span and polyphony are otherwise valid.
    invalid = deepcopy(rows)
    anchor = next(r for r in invalid if r["phrase"] == "guitar")
    anchor["cover_performance"]["cells"][0] = [51, 53, 56, 61, 68]
    anchor["cover_performance"]["technique"][0] = {
        "string_fret": [[5, 6], [4, 3], [3, 1], [2, 2], [1, 4]]
    }
    assert "Guitar / Keys:1:0: physical shape" in playability_violations(source, roster, invalid)


def test_barre_cannot_cross_a_lower_played_fret() -> None:
    from arrangement.playability import fretting_fingers

    assert fretting_fingers([[1, 3], [2, 4], [3, 3]]) == 2
    assert fretting_fingers([[1, 3], [2, 0], [3, 3]]) == 2
    assert fretting_fingers([[1, 3], [2, 2], [3, 3]]) == 3


def test_cover_requires_declared_phrase_role_independently_of_skill() -> None:
    roster = live_profile("keys")
    roster["players"][0].update(roles=["pulse"], alternates=[], simplify=False, level=5)
    material = phrase("strings", "strings", "harmony", [[60, 64, 67], [], [], []])
    assert arrange(passage(material), roster)[0]["status"] != "assigned"
    roster["players"][0]["roles"] = ["harmony"]
    assert arrange(passage(material), roster)[0]["cells"] == material["cells"]


def test_cover_respects_strict_skill_independently_of_role() -> None:
    roster = live_profile("keys")
    roster["players"][0].update(roles=["harmony"], alternates=[], simplify=False, level=1)
    material = {**phrase("strings", "strings", "harmony", [[60], [], [], []]), "level": 5}
    assert arrange(passage(material), roster)[0]["status"] != "assigned"
    material["level"] = 1
    assert arrange(passage(material), roster)[0]["cells"] == material["cells"]


def test_backing_cover_requires_an_explicit_backing_role() -> None:
    roster = live_profile("guitar")
    roster["players"][0].update(roles=["harmony"], alternates=[])
    source = passage(phrase("backing", "backing vocals", "backing", [[65]] * 4))
    assert arrange(source, roster)[0]["status"] != "assigned"
    roster["players"][0]["roles"].append("backing")
    assert arrange(source, roster)[0]["instrument"] == "guitar"


def test_strict_core_guitar_rejects_unplayable_chord_without_reduction() -> None:
    roster = live_profile("guitar")
    roster["players"][0].update(alternates=[], simplify=False)
    chord = [59, 62, 68, 69, 84]
    source = passage(phrase("original guitar chord", "guitar", "harmony", [chord, [], [], []]))
    assert arrange(source, roster)[0]["status"] != "assigned"


@pytest.mark.parametrize("cover", [None, False, True])
@pytest.mark.parametrize("equipment", [None, "Shared guitar rack"])
def test_guitar_tab_uses_each_selected_setup_with_matching_equipment(
    cover: bool | None, equipment: str | None, tmp_path: Path
) -> None:
    from research.score_loss import midi_attacks

    roster = live_profile("guitar")
    if cover is None:
        roster.pop("cover_non_band")
    else:
        roster["cover_non_band"] = cover
    player = roster["players"][0]
    player.update(
        roles=["harmony"],
        alternates=[{"instrument": "guitar", "model": "24-fret guitar", "roles": ["melody"]}],
    )
    if equipment is not None:
        player["equipment"] = equipment
        player["alternates"][0]["equipment"] = equipment
    else:
        player.pop("equipment", None)
    source = passage(
        phrase("harmony", "guitar", "harmony", [[59, 62, 68, 69, 84], [], [], []]),
        phrase("melody", "guitar", "melody", [[83, 85], [], [], []], bar=2),
    )
    report = render_arrangement(source, roster, tmp_path)
    rows = {r["phrase"]: r for r in report["decisions"]}
    assert rows["harmony"]["player"] == rows["melody"]["player"] == player["id"]
    assert all("_setup_index" not in row for row in rows.values())
    assert rows["harmony"]["cells"][0] == [59, 62, 68, 84]
    assert rows["melody"]["cells"][0] == [83, 85]
    tab = ET.parse(tmp_path / "parts/P1.tab.musicxml")
    bars = tab.findall(".//part/measure")
    assert max(int(n.text or "0") for n in bars[0].findall(".//technical/fret")) <= 21
    assert max(int(n.text or "0") for n in bars[1].findall(".//technical/fret")) == 24
    pitches = [
        (64, 59, 55, 50, 45, 40)[int(n.findtext("notations/technical/string", "0")) - 1]
        + int(n.findtext("notations/technical/fret", "0"))
        for n in tab.findall(".//note")
        if n.find("pitch") is not None and n.find("tie[@type='stop']") is None
    ]
    actual = midi_attacks(tmp_path / "guide.mid")[player["id"]]
    assert sorted(pitches) == sorted(n.pitch for n in actual)


def test_nonband_coverage_cannot_use_unselected_alternate_guitar() -> None:
    roster = live_profile("guitar")
    player = roster["players"][0]
    player.update(
        roles=["pulse"],
        alternates=[{"instrument": "guitar", "model": "24-fret guitar", "roles": ["melody"]}],
    )
    source = passage(
        phrase("riff", "guitar", "pulse", [[52], [], [], []]),
        phrase("horn", "brass", "melody", [[], [85], [], []]),
    )
    rows = {r["phrase"]: r for r in arrange(source, roster)}
    assert rows["riff"]["status"] == "assigned"
    assert rows["horn"]["status"] == "player_busy"
