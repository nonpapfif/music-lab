"""Rendering of core keyboard layers that share one physical keyboard staff."""

import io
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mido

from arrangement.allocation import arrange, parts
from arrangement.domain import Record
from arrangement.percussion_parts import performed_bars
from arrangement.score.export import cue_sheet, midi
from arrangement.score.live_effects import measured_cues
from arrangement.score.notation import score_xml

ROOT = Path(__file__).resolve().parents[1]
COMBINED = [[48, 60, 67, 72], [48, 67], [52, 69, 74], [55, 69]]


def keys_profile() -> Record:
    profile = json.loads((ROOT / "profiles/band-live.json").read_text())
    profile["players"] = [p for p in profile["players"] if p["instrument"] == "keys"]
    profile["players"][0]["alternates"] = []
    profile["share_keyboard_layers"] = True
    return profile


def phrase(name: str, notes: list[list[int]], holds: list[list[int]] | None = None) -> Record:
    return {
        "id": name,
        "instrument": name,
        "role": "harmony",
        "bar": 1,
        "cells": notes,
        "continuations": holds or [[] for _ in notes],
        "level": 2,
        "required": True,
        "effects": {"delay_candidate_ms": 320.0},
    }


def layered() -> tuple[Record, Record, list[Record]]:
    profile = keys_profile()
    source = {
        "title": "Layers",
        "tempo": 100,
        "phrases": [
            {**phrase("piano", [[48, 60], [48], [52], [55]]), "importance": 2},
            phrase("organ", [[67], [67], [69], [69]], [[], [67], [], [69]]),
            phrase("synth", [[72], [], [74], []]),
        ],
    }
    rows = arrange(source, profile)
    by_id = {r["phrase"]: r for r in rows}
    assert by_id["piano"]["shared_layers"] == ["piano", "organ", "synth"]
    assert by_id["piano"]["layer_performance"]["cells"] == COMBINED
    for member in ("organ", "synth"):
        assert by_id[member]["status"] == "assigned"
        assert by_id[member]["player"] == "Keys"
        assert "layer_performance" not in by_id[member]
    return source, profile, rows


def test_performed_bars_returns_the_combined_staff_once() -> None:
    _, _, rows = layered()
    physical = performed_bars(rows)
    assert list(physical) == [("Keys", 1)]
    assert physical["Keys", 1]["cells"] == COMBINED
    assert physical["Keys", 1]["continuations"] == [[], [67], [], [69]]


def test_measured_cues_ignore_layer_members() -> None:
    _, _, rows = layered()
    cues = measured_cues(rows)
    assert [(c.player, c.bar, c.effect) for c in cues] == [("Keys", 1, "delay")]


def test_notation_and_cue_sheet_name_the_layers() -> None:
    source, profile, rows = layered()
    tracks = list(parts(source, profile, rows))
    xml = ET.fromstring(score_xml(source["title"], 100, tracks, rows, source, share_layers=True))
    words = [n.text or "" for n in xml.findall(".//words")]
    assert "Layer: organ, synth" in words
    assert sum(w.startswith("Possible delay") for w in words) == 1
    attacks = [
        n
        for n in xml.findall(".//note")
        if n.find("pitch") is not None and n.find("tie[@type='stop']") is None
    ]
    assert len(attacks) == sum(map(len, COMBINED)) - 2
    cues = cue_sheet(source, rows)
    assert "organ is layered on the same keys staff and shares the current tone" in cues
    assert "synth is layered on the same keys staff and shares the current tone" in cues
    assert cues.count("possible delay") == 1


def test_midi_contains_each_layered_note_once() -> None:
    source, profile, rows = layered()
    tracks = list(parts(source, profile, rows))
    song = mido.MidiFile(file=io.BytesIO(midi(source["tempo"], tracks, rows, source)))
    onsets = [
        m.note for track in song.tracks for m in track if m.type == "note_on" and m.velocity > 0
    ]
    assert sorted(onsets) == sorted([48, 60, 67, 72, 48, 52, 69, 74, 55])


def test_native_alias_does_not_get_a_false_rearrangement_cue() -> None:
    profile = keys_profile()
    source: Record = {
        "title": "Alias",
        "tempo": 100,
        "phrases": [phrase("digital-piano", [[60]] * 4)],
    }
    rows = arrange(source, profile)
    xml = ET.fromstring(
        score_xml(
            source["title"],
            100,
            list(parts(source, profile, rows)),
            rows,
            source,
            share_layers=True,
        )
    )
    assert not any("Arranged from:" in (n.text or "") for n in xml.findall(".//words"))


def test_combined_organ_and_strings_stay_on_one_physical_staff(tmp_path: Path) -> None:
    from arrangement.engine import render_arrangement

    source = {
        "title": "Three layers",
        "tempo": 100,
        "phrases": [
            {**phrase("piano", [[60], [], [], []]), "importance": 5},
            phrase("organ", [[64], [], [], []]),
            phrase("strings", [[67], [], [], []]),
        ],
    }
    report = render_arrangement(source, keys_profile(), tmp_path)
    assert "heuristic" in report["allocation"]["status"]
    piano, organ, strings = report["decisions"]
    assert piano["shared_cover"] == strings["shared_cover"] == ["piano", "strings"]
    assert piano["shared_layers"] == organ["shared_layers"] == ["piano", "organ"]
    assert piano["layer_performance"] == piano["cover_performance"]
    assert len(report["practice_tracks"]) == 1
    song = mido.MidiFile(tmp_path / "guide.mid")
    assert [m.note for m in song if m.type == "note_on" and m.velocity] == [60, 64, 67]
