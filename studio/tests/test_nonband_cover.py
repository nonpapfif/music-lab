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
    for name in ("lead guitar", "rhythm guitar", "synth lead"):
        assert not additional_source(phrase("core", name, "hook", [[65]] * 4))
    assert additional_source(phrase("extra", "synth pad", "harmony", [[65]] * 4))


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


def live_chart() -> Record:
    return passage(
        phrase("pad", "keys", "harmony", [[60, 64, 67, 71, 74, 77], [], [], []], 3),
        phrase("voice", "vocals", "melody", [[67], [69], [], [71]]),
        phrase("bass", "bass", "bass", [[36], [33], [38], [31]]),
        phrase("kit", "drums", "drums", [[36, 42], [38, 42], [36, 42], [38, 42]]),
        phrase("piano", "piano", "harmony", [[60, 64, 67], [60, 64, 69], [62, 66, 69], []]),
        phrase(
            "strum",
            "guitar",
            "pulse",
            [
                [48, 52, 55, 60, 64],
                [45, 52, 57, 60, 64],
                [50, 57, 62, 66],
                [43, 50, 55, 59, 67],
            ],
        ),
        phrase("hook", "synth", "hook", [[76], [77], [], []], 3),
    )


def test_live_chart_keeps_five_owners_and_switches_after_a_silent_bar() -> None:
    source, roster = live_chart(), live_profile()
    original = deepcopy((source, roster))
    rows = arrange(source, roster)
    assert rows == arrange(source, roster)
    assert (source, roster) == original
    assert [row["bar"] for row in rows] == [1, 1, 1, 1, 1, 3, 3]
    assert {r["phrase"]: (r["owner"], r["instrument"]) for r in rows} == {
        "voice": ("Vocals", "vocals"),
        "bass": ("Bass", "bass"),
        "kit": ("Drums", "drums"),
        "piano": ("Keys", "keys"),
        "strum": ("Guitar / Keys", "guitar"),
        "pad": ("Guitar / Keys", "keys"),
        "hook": ("Keys", "synth"),
    }
    assert all(r["cells"] == r["source_cells"] and not r["changes"] for r in rows)
    tracks = {p["id"]: bars for p, bars in parts(source, roster, rows)}
    assert len(tracks) == 5 and all(not any(bars[1]) for bars in tracks.values())
    assert tracks["Guitar / Keys"][2][0] == [60, 64, 67, 71, 74, 77]


def test_live_chart_uses_compact_guitar_shapes_and_separates_keyboard_registers() -> None:
    rows = {r["phrase"]: r for r in arrange(live_chart(), live_profile())}
    guitar = rows["strum"]
    shapes = [step["string_fret"] for step in guitar["technique"]]
    assert shapes[0] == [[5, 3], [4, 2], [3, 0], [2, 1], [1, 0]]
    assert shapes[1] == [[5, 0], [4, 2], [3, 2], [2, 1], [1, 0]]
    for notes, shape in zip(guitar["cells"], shapes, strict=True):
        assert len({s for s, _ in shape}) == len(notes)
        assert [(64, 59, 55, 50, 45, 40)[s - 1] + f for s, f in shape] == notes
        frets = [f for _, f in shape if f]
        assert max(frets) <= 3 and max(frets) - min(frets) < 3
    for keys, bass, step in zip(
        rows["piano"]["cells"], rows["bass"]["cells"], rows["piano"]["technique"], strict=True
    ):
        assert step["hands"] == [[], keys]
        assert not keys or min(keys) > max(bass)
    left, right = rows["pad"]["technique"][0]["hands"]
    assert left + right == rows["pad"]["cells"][0]
    assert all(1 <= len(hand) <= 5 and hand[-1] - hand[0] <= 12 for hand in (left, right))


def test_live_tab_and_midi_preserve_only_the_admitted_notes() -> None:
    from io import BytesIO

    import mido

    from arrangement.score.playback import midi
    from arrangement.score.tablature import tab_xml

    roster = live_profile("guitar")
    roster["players"][0].update(alternates=[], range=[40, 96])
    raw = [[40, 41], [85], [85], [86]]
    source = passage(phrase("line", "guitar", "pulse", raw, holds=[[], [], [85], []]))
    rows = arrange(source, roster)
    assert rows[0]["source_cells"] == raw
    assert rows[0]["cells"] == [[41], [85], [85], [74]]
    assert rows[0]["changes"] == ["chord reduced", "octave displacement"]
    tracks = list(parts(source, roster, rows))
    staff = score_xml("Live", 100, tracks, rows, source, part_only=True)
    tab = ET.fromstring(tab_xml(staff, "guitar"))
    notes = tab.findall(".//note[pitch]")
    pairs = [(int(n.findtext(".//string", "0")), int(n.findtext(".//fret", "-1"))) for n in notes]
    assert pairs == [(6, 1), (1, 21), (1, 21), (1, 10)]
    assert notes[2].find("tie[@type='stop']") is not None
    song = mido.MidiFile(file=BytesIO(midi(100, tracks, rows, source)))
    assert [m.note for m in song if m.type == "note_on" and m.velocity] == [41, 85, 74]


def test_live_guitar_only_drops_the_unreachable_voice_at_a_barline() -> None:
    roster = live_profile("guitar")
    roster["players"][0].update(alternates=[])
    pickup = phrase("pickup", "guitar", "harmony", [[], [], [], [41]])
    chord = phrase("six-nine", "guitar", "harmony", [[41, 48, 55, 57, 62], [], [], []], 2)
    chord["continuations"][0] = [41]
    first, second = arrange(passage(pickup, chord), roster)
    assert second["cells"][0] == [41, 48, 55, 62]
    assert second["continuations"][0] == [41]
    assert second["technique"][0]["string_fret"][0] == first["technique"][-1]["string_fret"][0]
    assert second["changes"] == ["chord reduced to fit four fretting fingers"]


def test_live_guitar_logs_reattacks_when_an_open_dyad_must_move() -> None:
    roster = live_profile("guitar")
    roster["players"][0].update(alternates=[])
    cells = [[60, 64], [60, 64, 67], [], []]
    chord = phrase("triad", "guitar", "harmony", cells, holds=[[], [60, 64], [], []])
    row = arrange(passage(chord), roster)[0]
    assert row["cells"] == cells
    assert row["continuations"][1] == []
    assert row["changes"] == ["held note rearticulated for a position change"]
    assert len({s for s, _ in row["technique"][1]["string_fret"]}) == 3


@pytest.mark.parametrize(
    ("cells", "role", "sound"),
    [
        ([[67], [67], [67], [67]], "pad/sustain", "soft pad"),
        ([[67], [69], [], []], "lead line", "synth lead"),
        ([[67, 71], [], [], []], "harmony", "polyphonic synth"),
        ([[67, 71], []] * 4, "rhythmic stab", "short synth stab"),
    ],
)
def test_minifreak_sound_follows_the_residual_phrase(
    cells: list[list[int]], role: str, sound: str
) -> None:
    roster = live_profile("keys")
    player = roster["players"][0]
    player.update(player["alternates"][0], alternates=[])
    line = phrase("extra", "other", "harmony", cells)
    if role == "pad/sustain":
        line["continuations"] = [[], [67], [67], [67]]
    source = {**passage(line), "steps_per_beat": len(cells) // 4}
    row = arrange(source, roster)[0]
    assert row["equipment"] == "MiniFreak"
    assert row["cover_role"] == role and row["cover_sound"] == sound
    assert row["cells"] == cells and row["continuations"] == line["continuations"]


def test_unknown_cells_and_written_rests_have_different_review_statuses() -> None:
    gap = phrase("gap", "keys", "harmony", [[]] * 4)
    gap["cell_states"] = ["unknown", "rest", "rest", "rest"]
    rest = phrase("rest", "keys", "harmony", [[]] * 4, 2)
    rows = arrange(passage(gap, rest), live_profile())
    assert [r["status"] for r in rows] == ["missing_evidence", "source_rest"]
    assert all(r["player"] is None for r in rows)


@pytest.mark.parametrize(("bar", "message"), [(1, "fermata"), (2, "timeline")])
def test_live_chart_rejects_marks_past_the_recorded_end(bar: int, message: str) -> None:
    line = phrase("tail", "vocals", "melody", [[60], [], [], []], bar)
    line["fermatas"] = [2]
    source = passage(line)
    source["timeline"] = [{"bar": 1, "start": 0.0, "end": 1.2, "cell_starts": [0.0, 0.6]}]
    with pytest.raises(ValueError, match=message):
        arrange(source, live_profile())


def test_live_allocation_never_silently_drops_a_solver_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import Mock

    solver = Mock(return_value=Mock(success=False, message="No feasible lineup"))
    monkeypatch.setattr("arrangement.song_schedule.milp", solver)
    with pytest.raises(RuntimeError, match="Whole-song allocation failed: No feasible lineup"):
        arrange(live_chart(), live_profile())
    solver.assert_called_once()


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"instrument": "strings"}, "unknown instrument"),
        ({"roles": []}, "roles"),
        ({"range": [85, 40]}, "pitch range"),
        ({"polyphony": True}, "polyphony"),
        ({"level": 0}, "skill level"),
        ({"switch_rest_bars": -1}, "switch_rest_bars"),
        ({"simplify": "yes"}, "simplify"),
        ({"processor": " "}, "processor"),
        ({"equipment": ""}, "equipment"),
        ({"available_effects": "delay"}, "available_effects"),
        ({"alternates": [{"roles": ["harmony"]}]}, "alternate needs an instrument"),
        ({"can_sing_backing": True}, "pitch range"),
    ],
)
def test_live_profile_rejects_invalid_player_setup(overrides: Record, reason: str) -> None:
    roster = live_profile("guitar")
    roster["players"][0].update(overrides)
    with pytest.raises(ValueError, match=reason):
        arrange(live_chart(), roster)


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"importance": float("nan")}, "importance"),
        ({"bar": 0}, "positive integer"),
        ({"level": True}, "skill level"),
        ({"lyrics": ["one"]}, "syllable"),
        ({"fermatas": [4]}, "grid steps"),
        ({"cells": [[60], []]}, "grid cells"),
        ({"cells": [[60, 60], [], [], []]}, "distinct integer pitches"),
        ({"continuations": [[61], [], [], []]}, "sounding pitches"),
    ],
)
def test_live_chart_rejects_bad_evidence_before_allocation(overrides: Record, reason: str) -> None:
    vocal = phrase("lead", "vocals", "melody", [[60], [], [], []])
    with pytest.raises(ValueError, match=reason):
        arrange(passage({**vocal, **overrides}), live_profile())


@pytest.mark.parametrize("extra", [[[49], [], [], []], [[49], [42], [], []]])
def test_strict_kit_rejects_a_third_hand_without_stealing_a_hit(extra: list[list[int]]) -> None:
    roster = live_profile("drums")
    roster["players"][0]["simplify"] = False
    kit = phrase("kit", "drums", "drums", [[36, 38, 42], [], [], []])
    kit["importance"] = 5
    aux = phrase("aux", "percussion", "percussion", extra)
    rows = arrange(passage(kit, aux), roster)
    assert rows[1]["status"] == "player_busy"
    assert performed_bars(rows)["Drums", 1]["cells"] == kit["cells"]


def test_cover_retains_the_phrase_ledger_at_the_player_attack_limit() -> None:
    roster = live_profile("keys")
    roster["players"][0].update(alternates=[], level=1)
    notes = [[60], [62], [64], [65], [67], [69], [71], [72]]
    lead = phrase("lead", "other", "harmony", notes)
    source = {**passage(lead), "steps_per_beat": 2, "tempo": 120}
    row = arrange(source, roster)[0]
    assert row["source_cells"] == notes
    assert row["cells"] == [*notes[:6], [], []]
    assert row["changes"] == ["2 source notes omitted at live-play limits"]


def test_live_singer_cannot_be_both_lead_and_backing() -> None:
    roster = live_profile()
    roster["players"][0].update(can_sing_backing=True, backing_range=[48, 72], backing_level=3)
    with pytest.raises(ValueError, match="simultaneous backing"):
        arrange(live_chart(), roster)


def test_missing_and_duplicate_phrases_are_not_treated_as_silence() -> None:
    source = live_chart()
    source["phrases"].append(deepcopy(source["phrases"][0]))
    with pytest.raises(ValueError, match="Duplicate phrases id: pad"):
        arrange(source, live_profile())
    source["phrases"].pop()
    del source["phrases"][0]["cells"]
    with pytest.raises(ValueError, match="use null for missing evidence"):
        arrange(source, live_profile())
