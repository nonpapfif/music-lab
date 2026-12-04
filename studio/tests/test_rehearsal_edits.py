"""Regress the empty TAB, held-key screen, and documented section-name corrections."""

from pathlib import Path
from xml.etree import ElementTree as ET

import pytest
from pypdf import PdfReader

from arrangement.domain import Record
from arrangement.engine import render_arrangement
from arrangement.score.export import cue_sheet
from research.rehearsal_edits import corrected_sections, dedicated_guitar_profile
from research.rehearsal_geometry import keyboard_geometry


def test_keys_only_allocation_warns_in_tab_and_cues_and_has_guitar_alternative(
    tmp_path: Path,
) -> None:
    player = {
        "id": "Guitar / Keys",
        "instrument": "guitar",
        "roles": ["pulse", "harmony"],
        "level": 3,
        "range": [40, 85],
        "polyphony": 5,
        "simplify": True,
        "alternates": [
            {"instrument": "keys", "range": [36, 96], "polyphony": 8, "roles": ["harmony"]}
        ],
    }
    profile: Record = {
        "name": "Dual-role player",
        "players": [player],
    }
    source: Record = {
        "title": "Empty guitar reproduction",
        "tempo": 120,
        "phrases": [
            {
                "id": "guitar",
                "bar": 1,
                "instrument": "guitar",
                "role": "pulse",
                "cells": [[64], [64], [], []],
                "required": False,
                "level": 1,
            },
            {
                "id": "keys",
                "bar": 1,
                "instrument": "keys",
                "role": "harmony",
                "cells": [[48, 60, 72], [], [], []],
                "required": True,
                "level": 1,
            },
        ],
    }
    baseline = tmp_path / "baseline"
    report = render_arrangement(source, profile, baseline)
    tab = ET.parse(baseline / "parts/P1.tab.musicxml")
    staff = ET.parse(baseline / "parts/P1.musicxml")
    assert staff.findall(".//note/pitch")
    assert not tab.findall(".//note/pitch")
    warning = "WARNING: No guitar notes in this TAB."
    assert warning in [e.text for e in tab.findall(".//direction-type/words")]
    assert warning in PdfReader(baseline / "parts/P1.tab.pdf").pages[0].extract_text()
    assert warning in (baseline / "cues.md").read_text()
    assert warning in report["warnings"][0]

    alternate = dedicated_guitar_profile(profile, "Guitar / Keys", ["pulse"])
    assert player["alternates"]  # No in-place change to the original roster.
    fixed = tmp_path / "guitar"
    report = render_arrangement(source, alternate, fixed)
    tab = ET.parse(fixed / "parts/P1.tab.musicxml")
    assert len(tab.findall(".//note/pitch")) == 2
    assert not report.get("warnings")
    assert warning not in (fixed / "cues.md").read_text()
    assert report["decisions"][0]["instrument"] == "guitar"


def xml_note(value: int, duration: int, chord: bool = False) -> str:
    names = ["C", "C", "D", "D", "E", "F", "F", "G", "G", "A", "A", "B"]
    accidental = "<alter>1</alter>" if value % 12 in (1, 3, 6, 8, 10) else ""
    return (
        "<note>"
        + ("<chord/>" if chord else "")
        + f"<pitch><step>{names[value % 12]}</step>{accidental}"
        f"<octave>{value // 12 - 1}</octave></pitch><duration>{duration}</duration></note>"
    )


def test_geometry_counts_held_notes_across_staves_and_releases(tmp_path: Path) -> None:
    # Penthouse 123, m.17, offset 7200: the upper five keys remain sounding.
    upper = [62, 64, 66, 71, 73]
    lower = [45, 52, 57]
    body = "".join(xml_note(v, 9600, i > 0) for i, v in enumerate(upper))
    body += "<backup><duration>9600</duration></backup><forward><duration>7200</duration></forward>"
    body += "".join(xml_note(v, 2400, i > 0) for i, v in enumerate(lower))
    body += xml_note(60, 2400)
    # At 9600 both earlier chords expire. The next key must not include their holds.
    path = tmp_path / "keys.musicxml"
    path.write_text(
        f'<score-partwise><part><measure number="17">{body}</measure></part></score-partwise>'
    )
    result = keyboard_geometry(path)
    assert result["groups_over_6_onset_pitches"] == 0
    assert result["groups_over_6_pitched_notes"] == 1
    assert result["over_6_examples"] == [{"bar": "17", "offset": 7200, "pitches": lower + upper}]
    assert result["max_sounding_pitches"] == 8
    assert result["groups_unplayable_two_hands"] == 0


def test_two_hand_check_counts_held_notes_and_unique_keys(tmp_path: Path) -> None:
    # Each written chord fits two hands alone. Their overlap cannot fit two hands.
    upper = [60, 62, 64, 66, 68, 72]
    lower = [36, 38, 40, 42, 44, 60]  # doubled middle C is a single key
    body = "".join(xml_note(v, 9600, i > 0) for i, v in enumerate(upper))
    body += "<backup><duration>9600</duration></backup><forward><duration>2400</duration></forward>"
    body += "".join(xml_note(v, 2400, i > 0) for i, v in enumerate(lower))
    path = tmp_path / "keys.musicxml"
    path.write_text(
        f'<score-partwise><part><measure number="1">{body}</measure></part></score-partwise>'
    )
    result = keyboard_geometry(path)
    assert result["groups_over_6_onset_pitches"] == 0
    assert result["max_sounding_pitches"] == 11
    assert result["groups_unplayable_two_hands"] == 1
    assert len(result["two_hand_examples"][0]["pitches"]) == 11


def test_documented_sections_preserve_grid_and_drive_cues() -> None:
    # KICK BACK's recorded section starts on its prepared clock.
    sections = [
        {
            "name": "Chorus candidate",
            "start_bar": 9,
            "end_bar": 17,
            "start": 8.532798000796683,
            "end": 19.121240911441994,
            "evidence": {"functional_label": "chorus"},
        },
        {
            "name": "Verse candidate",
            "start_bar": 46,
            "end_bar": 65,
            "start": 52.06306330011619,
            "end": 75.59293643488364,
            "evidence": {"functional_label": "verse"},
        },
    ]
    edits = [
        {
            **section,
            "original_name": section["name"],
            "name": name,
            "evidence": note,
        }
        for section, name, note in zip(
            sections,
            ["Intro chant candidate", "First chorus candidate"],
            ["Version note: 9.5–19.4 s", "Version note: 51.8–66.3 s"],
            strict=True,
        )
    ]
    corrected = corrected_sections(sections, edits)
    for old, new in zip(sections, corrected, strict=True):
        assert {k: new[k] for k in ("start_bar", "end_bar", "start", "end", "evidence")} == {
            k: old[k] for k in ("start_bar", "end_bar", "start", "end", "evidence")
        }
    assert sections[0]["name"] == "Chorus candidate"
    with pytest.raises(ValueError, match="boundaries changed"):
        corrected_sections(sections, [{**edits[0], "start": 8.0}])
    source = {
        "title": "KICK BACK cue fixture",
        "tempo": 204,
        "sections": corrected,
        "phrases": [{"id": "end", "bar": 65}],
    }
    cues = cue_sheet(source, [])
    assert "- Bar 9: R1 Intro chant?" in cues
    assert "- Bar 46: R2 First chorus?" in cues
