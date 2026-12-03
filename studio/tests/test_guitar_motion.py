"""Contour cues preserve note attacks, and linked cues require realized single-string pairs."""

from copy import deepcopy
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from pypdf import PdfReader

from acoustic.features import RATE
from acoustic.guitar_motion import MOTION_KINDS, MOTION_METHOD, _oscillation, motions
from acoustic.guitar_techniques import METHOD, project
from acoustic.note_model import NoteSpan
from acoustic.transcription import GridTranscriber
from arrangement.allocation import arrange, parts
from arrangement.domain import Record
from arrangement.score.clock import ScoreClock
from arrangement.score.guitar_marks import guitar_marks
from arrangement.score.notation import score_xml
from arrangement.score.tablature import tab_pdf, tab_xml
from research.guitar_legato_eval import protocol_windows, window_count
from research.guitar_motion_score import strip_marks
from research.guitar_technique_score import CachedBasicPitch


def test_cyclic_pitch_not_single_ramp() -> None:
    t = np.arange(180) * 220 / RATE
    amplitude, fit, cycles, alternations = _oscillation(0.2 * np.sin(2 * np.pi * 5.5 * t))
    assert 0.17 < amplitude < 0.23 and fit > 0.9 and cycles >= 3 and alternations > 0.65
    assert _oscillation(np.linspace(0, 2, len(t))) == (0.0, 0.0, 0.0, 0.0)


def test_contour_follows_decoder_split_without_changing_notes() -> None:
    t = np.arange(round(RATE * 1.6)) / RATE
    f = 440 * 2 ** (np.clip((t - 0.35) / 0.4, 0, 1) / 12)
    x = 0.3 * np.sin(2 * np.pi * np.cumsum(f) / RATE) * np.exp(-t)
    notes = [NoteSpan(69, 0.1, 0.55, 0.9), NoteSpan(70, 0.54, 1.45, 0.95)]
    first = notes[0]
    rows = list(motions(x, notes))
    assert rows[0].note == first
    assert 0.75 < rows[0].values["high"] < 1.25
    assert notes == [first, NoteSpan(70, 0.54, 1.45, 0.95)]


def phrase() -> Record:
    return {
        "id": "guitar-1",
        "instrument": "guitar",
        "role": "pulse",
        "level": 2,
        "required": True,
        "bar": 1,
        "cells": [[69], [69], [71], []],
        "continuations": [[], [69], [], []],
    }


def test_bend_split_is_not_printed_as_second_attack() -> None:
    p = phrase()
    timeline = [{"bar": 1, "cell_starts": [0, 0.5, 1, 1.5], "end": 2}]
    notes = [NoteSpan(69, 0.01, 0.95, 0.9), NoteSpan(71, 1.01, 1.4, 0.9)]
    mark = {
        "pitch": 69,
        "start": 0.01,
        "end": 0.95,
        "score": 1.0,
        "kind": "bend",
        "amount": 2,
        "release": False,
        "motion_end": 1.3,
        "method": MOTION_METHOD,
    }
    project([p], timeline, notes, [mark])
    assert "guitar_technique_evidence" not in p


@pytest.mark.parametrize("kind", ["hammer_on", "pull_off", "slide"])
def test_motion_pair_must_survive_recognized_string_and_grid(kind: str, tmp_path: Path) -> None:
    if kind not in MOTION_KINDS:
        pytest.skip("Independent gate disabled this mark")
    p = phrase()
    timeline = [{"bar": 1, "cell_starts": [0, 0.5, 1, 1.5], "end": 2}]
    earlier, later = (71, 69) if kind == "pull_off" else (69, 71)
    p["cells"] = [[earlier], [earlier], [later], []]
    p["continuations"] = [[], [earlier], [], []]
    notes = [NoteSpan(earlier, 0.01, 0.99, 0.9), NoteSpan(later, 1.01, 1.4, 0.9)]
    mark = {
        "pitch": earlier if kind == "slide" else later,
        "start": 0.01 if kind == "slide" else 1.01,
        "end": 0.99 if kind == "slide" else 1.4,
        "score": 1.0,
        "kind": kind,
        "method": MOTION_METHOD,
        "source_pitch": earlier,
        "source_start": 0.01,
        "target_pitch": later,
        "target_start": 1.01,
    }
    project([p], timeline, notes, [mark])
    source: Record = {"title": "Motion", "tempo": 120, "phrases": [p]}
    profile = {
        "name": "Guitar",
        "players": [
            {
                "id": "Guitar",
                "instrument": "guitar",
                "roles": ["pulse"],
                "level": 3,
                "range": [40, 85],
                "polyphony": 5,
                "simplify": True,
            }
        ],
    }
    base = deepcopy(source)
    base["phrases"][0].pop("guitar_technique_evidence")
    decisions = arrange(source, profile)
    assert decisions == arrange(base, profile)
    assignment = decisions[0]
    earlier_fret, later_fret = earlier - 64, later - 64
    assignment["technique"][0]["string_fret"] = [[1, earlier_fret]]
    assignment["technique"][1]["string_fret"] = [[1, earlier_fret]]
    assignment["technique"][2]["string_fret"] = [[1, later_fret]]
    expected = {
        "hammer_on": "H from fret 5",
        "slide": "Slide up to fret 7",
        "pull_off": "P from fret 7",
    }[kind]
    assert not guitar_marks(p, assignment, (0.5,) * 4)
    marks = guitar_marks(p, assignment, (0.5,) * 4, pull_off_enabled=True)
    assert list(marks.values()) == [[expected]]
    tracks = list(parts(source, profile, decisions))
    # Old saved evidence without an explicit selection must not print in either writer.
    default_staff = score_xml("Motion", 120, tracks, decisions, source, True)
    assert not ET.fromstring(default_staff).findall(".//other-technical")
    default_pdf = tmp_path / "default-tab.pdf"
    tab_pdf(
        source,
        tracks[0][0],
        decisions,
        ScoreClock.from_source(source, 1),
        default_pdf,
        default_staff,
    )
    assert expected not in "\n".join(page.extract_text() for page in PdfReader(default_pdf).pages)
    source["guitar_pull_off"] = True
    staff = score_xml("Motion", 120, tracks, decisions, source, True)
    xml = tab_xml(staff, "guitar")
    control = tab_xml(score_xml("Motion", 120, tracks, decisions, base, True), "guitar")
    assert [e.text for e in ET.fromstring(xml).findall(".//other-technical")] == [expected]
    assert strip_marks(xml) == strip_marks(control)
    pdf = tmp_path / "tab.pdf"
    tab_pdf(source, tracks[0][0], decisions, ScoreClock.from_source(source, 1), pdf, staff)
    assert expected in "\n".join(page.extract_text() for page in PdfReader(pdf).pages)
    assignment["technique"][2]["string_fret"] = [[2, later - 59]]
    assert not guitar_marks(p, assignment, (0.5,) * 4, pull_off_enabled=True)
    assignment["technique"][2]["string_fret"] = [[1, later_fret]]
    p["musician_edited_steps"] = [1]
    assert not guitar_marks(p, assignment, (0.5,) * 4, pull_off_enabled=True)


def test_protocol_labels_pair_at_most_one_mark_per_window() -> None:
    item = {"task": "on-off_soft_70", "beats": [i * 0.8586 for i in range(160)], "seconds": 138.0}
    windows = protocol_windows(item, "hammer_on")
    assert len(windows) == 3
    t = windows[0][0] + 1
    assert window_count(
        item,
        [{"start": t, "kind": "hammer_on"}, {"start": t + 0.1, "kind": "hammer_on"}],
        "hammer_on",
    ) == {"tp": 1, "fp": 1, "fn": 2, "seconds": 138.0}


@pytest.mark.parametrize(
    "alias",
    [
        "guitar",
        "lead-guitar",
        "rhythm-guitar",
        "electric-guitar",
        "acoustic-guitar",
        "guitars",
        "Lead_Guitar_2",
    ],
)
@pytest.mark.parametrize(
    "origin", ["user_supplied", "demucs_estimate", "aligned_stem", "unseparated_mix"]
)
@pytest.mark.parametrize("dedicated", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_motion_route_uses_shared_guitar_alias_and_isolation_gate(
    alias: str, origin: str, dedicated: bool, enabled: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[object, ...]] = []

    def record(*args: object) -> None:
        calls.append(args)

    monkeypatch.setattr("acoustic.guitar_techniques.add_motion_evidence", record)
    monkeypatch.setattr("acoustic.guitar_techniques.add_technique_evidence", lambda *a: None)
    notes = [NoteSpan(69, 0.0, 0.42, 0.9)]
    x = 0.2 * np.sin(2 * np.pi * 440 * np.arange(RATE) / RATE)
    timeline = [
        {
            "bar": 1,
            "start": 0.0,
            "end": 1.0,
            "beats": [0.0, 0.5],
            "cell_starts": [0.0, 0.25, 0.5, 0.75],
        }
    ]
    result = GridTranscriber(
        CachedBasicPitch(notes), dedicated_guitar=dedicated, guitar_pull_off=enabled
    ).transcribe(alias, origin, x, timeline, 2, 2)
    assert result["model_notes"] and result["model_notes"][0]["pitch"] == 69
    assert bool(calls) == (enabled and dedicated and origin == "user_supplied")


@pytest.mark.parametrize(
    "alias",
    [
        "guitar",
        "lead-guitar",
        "rhythm-guitar",
        "electric-guitar",
        "acoustic-guitar",
        "guitars",
        "Lead_Guitar_2",
    ],
)
def test_realized_mark_accepts_transcription_guitar_aliases(alias: str) -> None:
    p = phrase()
    p["instrument"] = alias
    p["guitar_technique_evidence"] = [
        {
            "step": 0,
            "pitch": 69,
            "kind": "palm_mute",
            "score": 1.0,
            "method": METHOD,
        },
        {"step": 0, "pitch": 69, "kind": "vibrato", "score": 1.0, "method": MOTION_METHOD},
    ]
    assignment = {
        "instrument": "guitar",
        "source_instrument": alias,
        "cells": p["cells"],
        "continuations": p["continuations"],
        "technique": [
            {"string_fret": [[1, 5]]},
            {"string_fret": [[1, 5]]},
            {"string_fret": [[1, 7]]},
            {"string_fret": []},
        ],
    }
    labels = guitar_marks(p, assignment, (0.5,) * 4, enabled=True)[(0, 69)]
    assert labels == ["P.M.", "Vib."] if "vibrato" in MOTION_KINDS else labels == ["P.M."]
