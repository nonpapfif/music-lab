import io
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mido

from arrangement.allocation import arrange, parts
from arrangement.domain import Record
from arrangement.engine import render_arrangement
from arrangement.score.playback import midi

ROOT = Path(__file__).resolve().parents[1]


def inputs() -> tuple[Record, Record]:
    roster = json.loads((ROOT / "profiles" / "six-two-guitars.json").read_text())
    kit = {
        "id": "kit",
        "bar": 1,
        "role": "drums",
        "instrument": "drums",
        "required": True,
        "level": 1,
        "cells": [[36, 42], [], [38], []],
        "evidence": "Kit stem",
    }
    aux = {
        **kit,
        "id": "hats",
        "role": "percussion",
        "instrument": "percussion",
        "cells": [[42], [42], [42], [42]],
        "evidence": "Percussion stem",
    }
    return {"title": "Shared kit", "tempo": 120, "phrases": [kit, aux]}, roster


def test_one_drummer_exports_both_sources_once_per_pitch(tmp_path: Path) -> None:
    source, roster = inputs()
    source["key"] = "D major"
    report = render_arrangement(source, roster, tmp_path)
    decisions = report["decisions"]
    assert [(r["phrase"], r["status"], r["player"], r["evidence"]) for r in decisions] == [
        ("kit", "assigned", "Drums", "Kit stem"),
        ("hats", "assigned", "Drums", "Percussion stem"),
    ]
    assert [r["source_cells"] for r in decisions] == [p["cells"] for p in source["phrases"]]
    assert all(set(r["shared_percussion"]) == {"kit", "hats"} for r in decisions)
    expected = [[36, 42], [42], [38, 42], [42]]
    song = mido.MidiFile(tmp_path / "guide.mid")
    attacks = []
    tick = 0
    for msg in next(tr for tr in song.tracks if tr.name == "Drums"):
        tick += msg.time
        if msg.type == "note_on":
            assert msg.channel == 9
            attacks.append((tick, msg.note))
    assert attacks == [
        (beat * song.ticks_per_beat, n) for beat, cell in enumerate(expected) for n in cell
    ]
    xml = ET.parse(tmp_path / "parts/P6.musicxml")
    mapped = {
        m.get("id"): int(m.findtext("midi-unpitched", "0")) - 1
        for m in xml.findall(".//midi-instrument")
    }
    assert [mapped[i.get("id")] for i in xml.findall(".//note/instrument")] == [
        n for cell in expected for n in cell
    ]
    assert len(xml.findall(".//note/chord")) == 2
    assert xml.find(".//key") is None
    assert ET.parse(tmp_path / "score.musicxml").findtext(".//key/fifths") == "2"
    assert len(report["practice_tracks"]) == 6


def test_limbs_polyphony_and_two_dedicated_drummers() -> None:
    source, roster = inputs()
    drummer = roster["players"][-1]
    source["phrases"][0].update(cells=[[36, 38, 42], [36], [36], []])
    source["phrases"][1].update(cells=[[49], [38, 42], [35], [42]], required=False)
    drummer["polyphony"] = 3
    rows = arrange(source, roster)
    assert rows[1]["cells"] == [[], [38, 42], [], [42]]
    assert rows[1]["changes"] == ["2 percussion hits omitted at simultaneous-play limits"]
    drummer["polyphony"] = 2
    rows = arrange(source, roster)
    assert len(rows[1]["cells"][1]) == 1
    source, roster = inputs()
    roster["players"] = [drummer, {**drummer, "id": "Aux percussion"}]
    rows = arrange(source, roster)
    assert {r["player"] for r in rows} == {"Drums", "Aux percussion"}
    assert all("shared_percussion" not in r for r in rows)
    musical_tracks = list(parts(source, roster, rows))
    song = mido.MidiFile(file=io.BytesIO(midi(120, musical_tracks, rows, source)))
    assert all(any(m.type == "note_on" for m in track) for track in song.tracks)
    assert [next((m.port for m in track if m.type == "midi_port"), 0) for track in song.tracks] == [
        0,
        1,
    ]


def test_alternate_instrument_rest_in_tab_keeps_ensemble_fermata() -> None:
    from arrangement.score.notation import score_xml
    from arrangement.score.tablature import tab_xml

    source, _ = inputs()
    source["phrases"] = [
        {
            **source["phrases"][0],
            "id": "switch",
            "instrument": "synth",
            "role": "harmony",
            "cells": [[72], [], [], []],
        }
    ]
    source["fermatas"] = [{"bar": 1, "step": 0}]
    roster = json.loads((ROOT / "profiles" / "six-piece.json").read_text())
    player = roster["players"][1]
    player["roles"] = ["pulse"]
    roster["players"] = [player]
    rows = arrange(source, roster)
    assert rows[0]["instrument"] == "synth"
    staff = score_xml(
        source["title"], 120, list(parts(source, roster, rows)), rows, source, part_only=True
    )
    tab = ET.fromstring(tab_xml(staff, "guitar"))
    first = tab.find(".//note")
    assert first is not None and first.find("rest") is not None
    assert first.find("notations/fermata") is not None
