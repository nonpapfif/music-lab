"""Contour cues preserve note attacks, and linked cues require realized single-string pairs."""

from copy import deepcopy
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from acoustic.features import RATE
from acoustic.guitar_motion import MOTION_KINDS, MOTION_METHOD, _oscillation, motions
from acoustic.guitar_techniques import project
from acoustic.note_model import NoteSpan
from acoustic.transcription import GridTranscriber
from arrangement.allocation import arrange, parts
from arrangement.domain import Record
from arrangement.score.guitar_marks import guitar_marks
from arrangement.score.notation import score_xml
from arrangement.score.tablature import tab_xml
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


@pytest.mark.parametrize("kind", ["hammer_on", "slide"])
def test_motion_pair_must_survive_recognized_string_and_grid(kind: str) -> None:
    if kind not in MOTION_KINDS:
        pytest.skip("Independent gate disabled this mark")
    p = phrase()
    timeline = [{"bar": 1, "cell_starts": [0, 0.5, 1, 1.5], "end": 2}]
    notes = [NoteSpan(69, 0.01, 0.99, 0.9), NoteSpan(71, 1.01, 1.4, 0.9)]
    mark = {
        "pitch": 71 if kind == "hammer_on" else 69,
        "start": 1.01 if kind == "hammer_on" else 0.01,
        "end": 1.4 if kind == "hammer_on" else 0.99,
        "score": 1.0,
        "kind": kind,
        "method": MOTION_METHOD,
        "source_pitch": 69,
        "source_start": 0.01,
        "target_pitch": 71,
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
    assignment["technique"][0]["string_fret"] = [[1, 5]]
    assignment["technique"][1]["string_fret"] = [[1, 5]]
    assignment["technique"][2]["string_fret"] = [[1, 7]]
    expected = "H from fret 5" if kind == "hammer_on" else "Slide up to fret 7"
    marks = guitar_marks(p, assignment, (0.5,) * 4)
    assert list(marks.values()) == [[expected]]
    tracks = list(parts(source, profile, decisions))
    xml = tab_xml(score_xml("Motion", 120, tracks, decisions, source, True), "guitar")
    control = tab_xml(score_xml("Motion", 120, tracks, decisions, base, True), "guitar")
    assert [e.text for e in ET.fromstring(xml).findall(".//other-technical")] == [expected]
    assert strip_marks(xml) == strip_marks(control)
    assignment["technique"][2]["string_fret"] = [[2, 12]]
    assert not guitar_marks(p, assignment, (0.5,) * 4)
    assignment["technique"][2]["string_fret"] = [[1, 7]]
    p["musician_edited_steps"] = [1]
    assert not guitar_marks(p, assignment, (0.5,) * 4)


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
    ["guitar", "lead-guitar", "rhythm-guitar", "electric-guitar", "acoustic-guitar", "guitars"],
)
@pytest.mark.parametrize(
    "origin", ["user_supplied", "demucs_estimate", "aligned_stem", "unseparated_mix"]
)
def test_motion_route_uses_shared_guitar_alias_and_isolation_gate(
    alias: str, origin: str, monkeypatch: pytest.MonkeyPatch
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
    result = GridTranscriber(CachedBasicPitch(notes)).transcribe(alias, origin, x, timeline, 2, 2)
    assert result["model_notes"] and result["model_notes"][0]["pitch"] == 69
    assert bool(calls) == (origin == "user_supplied")
