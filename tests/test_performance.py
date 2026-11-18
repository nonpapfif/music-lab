"""End-to-end cross-format agreement and instrument-constraint regressions."""

import io
import json
import wave
from pathlib import Path
from xml.etree import ElementTree as ET

import mido  # type: ignore[import-untyped]
import numpy as np
import pytest
from pypdf import PdfReader

from allocation import arrange, parts
from arrangement_domain import Record
from engine import render_arrangement
from playback import SAMPLE_RATE, midi

ROOT = Path(__file__).resolve().parents[1]


def profile(name: str) -> Record:
    return json.loads((ROOT / "profiles" / f"{name}.json").read_text())


def phrase(name: str, bar: int, cells: list[list[int]], role: str = "melody") -> Record:
    return {"id": name, "bar": bar, "cells": cells, "role": role, "required": True, "level": 2}


def test_ties_recorded_clock_and_final_partial_beat(tmp_path: Path) -> None:
    p1 = phrase("call", 1, [[60], [60], [62], [62], [62], []])
    p2 = phrase("answer", 2, [[64], [65], [], [], [], []])
    p1["continuations"] = [[], [60], [], [62], [], []]
    source: Record = {
        "title": "Partial ending",
        "tempo": 120,
        "beats_per_bar": 3,
        "steps_per_beat": 2,
        "phrases": [p1, p2],
        "timeline": [
            {"bar": 1, "start": 0.0, "end": 1.5, "cell_starts": [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]},
            {"bar": 2, "start": 1.5, "end": 1.9, "cell_starts": [1.5, 1.75]},
        ],
    }
    render_arrangement(source, profile("two-keys"), tmp_path)
    song = mido.MidiFile(tmp_path / "guide.mid")
    seconds = 0.0
    notes = []
    for message in song:
        seconds += message.time
        if message.type == "note_on":
            notes.append((round(seconds, 4), message.note))
    assert notes == [(0, 60), (0.5, 62), (1.0, 62), (1.5, 64), (1.75, 65)]
    assert seconds == pytest.approx(1.9, abs=1e-6)
    with wave.open(str(tmp_path / "guide.wav")) as guide:
        assert guide.getframerate() == SAMPLE_RATE
        samples = np.frombuffer(guide.readframes(guide.getnframes()), dtype="<i2")
    assert len(samples) == round(1.9 * SAMPLE_RATE)
    assert np.abs(samples).max() > 1000
    assert not np.any(samples[int(1.25 * SAMPLE_RATE) + 1 : int(1.5 * SAMPLE_RATE)])
    xml = ET.parse(tmp_path / "score.musicxml")
    assert len(xml.findall(".//tie[@type='start']")) == 2
    assert len(xml.findall(".//tie[@type='stop']")) == 2
    assert len(xml.findall(".//measure[@implicit='yes']")) == 3
    assert xml.find(".//staves").text == "2"  # type: ignore[union-attr]


def test_physical_limits_equipment_and_switch_gap() -> None:
    player = profile("six-piece")["players"][1]
    player.update(
        roles=["melody"],
        alternates=[
            {"instrument": "synth", "roles": ["harmony"], "range": [36, 96], "polyphony": 4}
        ],
    )
    source: Record = {
        "title": "Switch test",
        "tempo": 120,
        "phrases": [
            {**phrase("guitar", 1, [[64], [], [], []]), "importance": 2},
            phrase("too-soon", 2, [[60, 64, 67], [], [], []], "harmony"),
            phrase("after-rest", 3, [[60, 64, 67], [], [], []], "harmony"),
        ],
    }
    rows = arrange(source, {"name": "Switcher", "players": [player]})
    assert [r["instrument"] for r in rows] == ["guitar", None, "synth"]
    assert rows[0]["technique"][0]["string_fret"] == [[1, 0]]
    assert rows[2]["technique"][0]["hands"] == [[], [60, 64, 67]]
    players = profile("two-keys")["players"][1:]
    for p in players:
        p.update(roles=["melody"], equipment="One shared workstation")
    source["phrases"] = [phrase("a", 1, [[60], [], [], []]), phrase("b", 1, [[62], [], [], []])]
    rows = arrange(source, {"name": "Equipment constraint", "players": players})
    assert sorted(r["status"] for r in rows) == ["assigned", "player_busy"]


def test_simplifications_preserve_source_and_playable_strings(tmp_path: Path) -> None:
    player = profile("six-piece")["players"][1]
    player.update(polyphony=2, level=1, range=[52, 76], roles=["harmony"], alternates=[])
    source = {
        "title": "String shape",
        "tempo": 90,
        "phrases": [phrase("color", 1, [[40, 55, 59, 64], [], [], []], "harmony")],
    }
    report = render_arrangement(source, {"name": "Guitar", "players": [player]}, tmp_path)
    row = report["decisions"][0]
    assert row["source_cells"][0] == [40, 55, 59, 64]
    assert row["cells"][0] == [52, 64]
    assert set(row["changes"]) == {"octave displacement", "chord reduced"}
    tab = ET.parse(tmp_path / "parts/P1.tab.musicxml")
    assert tab.findtext(".//staff-lines") == "6"
    frets = [
        (int(n.findtext("string", "0")), int(n.findtext("fret", "0")))
        for n in tab.findall(".//technical")
    ]
    assert len({s for s, _ in frets}) == 2
    assert [[64, 59, 55, 50, 45, 40][s - 1] + f for s, f in frets] == row["cells"][0]


def test_pdf_full_and_individual_rasters(tmp_path: Path) -> None:
    source = json.loads((ROOT / "examples/passage.json").read_text())
    render_arrangement(source, profile("two-guitars"), tmp_path)
    ink_counts = []
    for path in [tmp_path / "score.pdf", *sorted((tmp_path / "parts").glob("P?.pdf"))]:
        pdf = PdfReader(path)
        assert source["title"] in pdf.pages[0].extract_text()
        assert "104.0 BPM" in pdf.pages[0].extract_text()
        for page in pdf.pages:
            image = page.images[0].image
            assert image is not None
            assert image.width == 2480
            ink = np.asarray(image.convert("L")) < 185
            assert 0.0005 < ink.mean() < 0.3
            assert ink.any(axis=1).sum() > 80
            ink_counts.append(int(ink.sum()))
    assert len(set(ink_counts)) > 3


def test_sixteen_pitched_performers_use_second_midi_port() -> None:
    template = profile("two-keys")["players"][1]
    players = [dict(template, id=f"Key {i}", roles=[f"part {i}"]) for i in range(16)]
    source = {
        "title": "Ports",
        "tempo": 120,
        "phrases": [phrase(str(i), 1, [[60 + i], [], [], []], f"part {i}") for i in range(16)],
    }
    roster = {"name": "Sixteen keys", "players": players}
    rows = arrange(source, roster)
    song = mido.MidiFile(
        file=io.BytesIO(midi(120, list(parts(source, roster, rows)), rows, source))
    )
    assert len(song.tracks) == 16
    assert any(m.type == "midi_port" and m.port == 1 for m in song.tracks[15])
    assert all(m.channel != 9 for track in song.tracks for m in track if m.type == "note_on")


def test_whole_song_reserves_switcher_for_required_hook() -> None:
    switcher = profile("six-piece")["players"][1]
    switcher.update(roles=["pulse"], alternates=[{"instrument": "synth", "roles": ["hook"]}])
    other = {**switcher, "id": "Second guitar", "alternates": []}
    source = {
        "title": "Save the hook",
        "tempo": 100,
        "phrases": [
            {**phrase("pickup", 1, [[60], [], [], []], "pulse"), "required": False},
            phrase("synth-hook", 2, [[64], [], [], []], "hook"),
        ],
    }
    rows = arrange(source, {"name": "Lookahead", "players": [switcher, other]})
    assert [(r["player"], r["instrument"]) for r in rows] == [
        ("Second guitar", "guitar"),
        (switcher["id"], "synth"),
    ]


def test_tie_uses_same_string_across_bar_and_one_attack() -> None:
    p = profile("six-two-guitars")["players"][1]
    first = phrase("held", 1, [[], [], [], [60, 64, 67]], "harmony")
    second = phrase("chord", 2, [[64, 67], [], [], []], "harmony")
    second["continuations"] = [[64, 67], [], [], []]
    source = {"title": "Held shape", "tempo": 100, "phrases": [first, second]}
    roster = {"name": "One guitarist", "players": [p]}
    rows = arrange(source, roster)
    start = dict(zip(rows[0]["cells"][3], rows[0]["technique"][3]["string_fret"]))
    end = dict(zip(rows[1]["cells"][0], rows[1]["technique"][0]["string_fret"]))
    assert end == {n: start[n] for n in (64, 67)}
    song = mido.MidiFile(
        file=io.BytesIO(midi(100, list(parts(source, roster, rows)), rows, source))
    )
    assert sum(m.type == "note_on" for m in song) == 3


def test_both_six_person_lineups_include_rhythm_section() -> None:
    for name, count in [("six-two-guitars", 2), ("six-two-keys", 1)]:
        sounds = [p["instrument"] for p in profile(name)["players"]]
        assert len(sounds) == 6 and sounds.count("guitar") == count
        assert {"bass", "drums", "vocals"} <= set(sounds)


def test_long_score_engraves_bounded_systems_and_all_part_pages(tmp_path: Path) -> None:
    passages = [phrase(f"line-{bar}", bar, [[60], [], [62], []]) for bar in range(1, 81)]
    source = {"title": "Eighty bars", "tempo": 180, "phrases": passages}
    roster = profile("two-guitars")
    render_arrangement(source, roster, tmp_path)
    pdfs = [tmp_path / "score.pdf", *sorted((tmp_path / "parts").glob("P?.pdf"))]
    assert len(pdfs) == 4
    for path in pdfs:
        pdf = PdfReader(path)
        expected = 10 if path.name == "score.pdf" else 5
        assert len(pdf.pages) == expected
        for index, page in enumerate(pdf.pages, 1):
            assert f"{index} / {expected}" in page.extract_text()
            img = page.images[0].image
            assert img is not None
            ink = np.asarray(img.resize((220, 310)).convert("L")) < 190
            assert ink.any(axis=1).sum() > 12
            assert ink.mean() < 0.3
        xml = ET.parse(path.with_suffix(".musicxml"))
        first = xml.findall("part/measure")
        breaks = [int(m.get("number", "0")) for m in first if m.find("print") is not None]
        assert {n for n in range(5, 81, 4)} <= set(breaks)


def test_effect_cues_only_offer_declared_devices() -> None:
    from score_export import cue_sheet

    switcher = profile("six-piece")["players"][1]
    source: Record = {
        "title": "Delay cue",
        "tempo": 100,
        "phrases": [
            {**phrase("echo", 1, [[60], [], [], []]), "effects": {"delay_candidate_ms": 360}},
            phrase("dry", 2, [[59], [], [], []]),
        ],
    }
    roster = {"name": "Quad Cortex rig", "players": [switcher]}
    rows = arrange(source, roster)
    sheet = cue_sheet(source, rows)
    assert "Engage delay on Quad Cortex" in sheet
    assert "After bar 1" in sheet and "bypass delay" in sheet
    untouched = profile("two-guitars")
    sheet = cue_sheet(source, arrange(source, untouched))
    assert "written attacks dry" in sheet
    assert "Engage" not in sheet


def test_instrument_plus_backing_owned_guides_and_mix_minus(tmp_path: Path) -> None:
    import soundfile as sf  # type: ignore[import-untyped]

    players = profile("two-keys")["players"][:2]
    players[1]["roles"] = ["melody"]
    players[0].update(
        roles=["pulse"], level=2, can_sing_backing=True, backing_range=[48, 72], backing_level=2
    )
    source = {
        "title": "Band chorus",
        "tempo": 120,
        "phrases": [
            phrase("strum", 1, [[55], [], [55], []], "pulse"),
            phrase("backing", 1, [[67], [69], [], []], "backing"),
            phrase("lead", 1, [[72], [], [], []], "melody"),
        ],
    }
    profile_data = {"name": "Singing guitarist", "players": players}
    report = render_arrangement(source, profile_data, tmp_path)
    by_id = {row["phrase"]: row for row in report["decisions"]}
    assert by_id["strum"]["owner"] == by_id["backing"]["owner"] == "Guitar"
    assert by_id["strum"]["instrument"] == "guitar"
    assert by_id["backing"]["instrument"] == "vocals"
    rows = report["practice_tracks"]
    assert [row["player"] for row in rows] == ["Guitar", "Keys 1"]
    full, rate = sf.read(tmp_path / "guide.wav", dtype="int16")
    for row in rows:
        guide, guide_rate = sf.read(tmp_path / row["guide"], dtype="int16")
        minus, minus_rate = sf.read(tmp_path / row["minus_one"], dtype="int16")
        assert guide_rate == minus_rate == rate
        assert len(guide) == len(minus) == len(full)
        assert (
            np.abs(full.astype(np.int32) - minus.astype(np.int32) - guide.astype(np.int32)).max()
            <= 1
        )
    assert (
        ET.parse(tmp_path / "parts/P3.musicxml").findtext(".//part-name")
        == "Guitar (backing vocals)"
    )
    players[0].pop("can_sing_backing")
    rows = arrange(source, profile_data)
    assert next(row for row in rows if row["phrase"] == "backing")["owner"] is None
