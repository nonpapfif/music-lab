"""End-to-end cross-format agreement and instrument-constraint regressions."""

import io
import json
import wave
from pathlib import Path
from xml.etree import ElementTree as ET

import mido
import numpy as np
import pytest
from pypdf import PdfReader

from arrangement.allocation import arrange, parts
from arrangement.domain import Record
from arrangement.engine import render_arrangement
from arrangement.score.playback import SAMPLE_RATE, midi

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
    assert len(xml.findall(".//tie[@type='start']")) == 0
    assert len(xml.findall(".//tie[@type='stop']")) == 0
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
    from arrangement.score.export import cue_sheet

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
    import soundfile as sf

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


def test_fractional_pickup_has_musical_tempo_and_recorded_onsets(tmp_path: Path) -> None:
    p = phrase("pickup", 1, [[], [64], [65], [], [], [], [], []])
    source: Record = {
        "title": "Fractional pickup",
        "tempo": 102,
        "steps_per_beat": 2,
        "phrases": [p],
        "timeline": [
            {
                "bar": 1,
                "kind": "pickup",
                "start": 0.0,
                "end": 0.5928,
                "cell_starts": [0.0, 0.004167, 0.298486],
            }
        ],
    }
    render_arrangement(source, profile("two-keys"), tmp_path)
    assert "102.0 BPM" in PdfReader(tmp_path / "score.pdf").pages[0].extract_text()
    xml = ET.parse(tmp_path / "score.musicxml")
    assert xml.findtext(".//per-minute") == "102.0"
    scale = int(xml.findtext(".//divisions", "0"))
    durations = [int(n.text or 0) for n in xml.findall("part/measure")[0].findall("note/duration")]
    assert [d / scale * 60 / 102 for d in durations] == pytest.approx(
        [0.004167, 0.294319, 0.294314], abs=0.0001
    )
    song = mido.MidiFile(tmp_path / "guide.mid")
    time = 0.0
    starts = []
    for msg in song:
        time += msg.time
        if msg.type == "set_tempo":
            assert 60_000_000 / msg.tempo == pytest.approx(102, abs=0.001)
        if msg.type == "note_on":
            starts.append(time)
    assert starts == pytest.approx([0.004167, 0.298486], abs=0.00005)
    assert time == pytest.approx(0.5928, abs=0.00005)
    p["cells"][-1] = [72]
    with pytest.raises(ValueError, match="beyond the recorded bar"):
        arrange(source, profile("two-keys"))


def test_exact_octave_reattacks_and_held_chord_simplification() -> None:
    p = phrase("octaves", 1, [[60, 72], [60, 72], [], []], "harmony")
    p["continuations"] = [[], [60], [], []]
    keys = profile("five-piece")["players"][2]
    roster = {"name": "Keys", "players": [keys]}
    src: Record = {"title": "Octaves", "tempo": 120, "phrases": [p]}
    rows = arrange(src, roster)
    assert rows[0]["continuations"] == [[], [60], [], []]
    song = mido.MidiFile(file=io.BytesIO(midi(120, list(parts(src, roster, rows)), rows, src)))
    assert [m.note for m in song if m.type == "note_on"] == [60, 72, 72]
    keys["range"] = [60, 71]
    assert arrange(src, roster)[0]["continuations"][1] == []
    p["cells"] = [[48], [48], [], []]
    p["continuations"] = [[], [48], [], []]
    assert arrange(src, roster)[0]["continuations"][1] == [60]
    keys.update(range=[48, 84], level=1)
    chord = [60, 64, 67]
    p.update(level=3, cells=[chord] * 8, continuations=[[], *[chord] * 7])
    src["steps_per_beat"] = 2
    rows = arrange(src, roster)
    assert all(cell == [60, 67] for cell in rows[0]["cells"])
    song = mido.MidiFile(file=io.BytesIO(midi(120, list(parts(src, roster, rows)), rows, src)))
    assert [m.note for m in song if m.type == "note_on"] == [60, 67]
    assert song.length == pytest.approx(2.0)


@pytest.mark.parametrize(
    "name", ["five-piece", "six-piece", "six-two-keys", "six-two-guitars", "band-live"]
)
def test_vocal_hook_and_piano_aliases(name: str) -> None:
    roster = profile(name)
    melody = phrase("chorus", 1, [[64], [67], [], []], "hook")
    melody.update(instrument="vocals", base_role="melody", importance=4)
    harmony = phrase("triad", 1, [[60, 64, 67], [], [], []], "harmony")
    src = {"title": "Chorus", "tempo": 102, "phrases": [melody, harmony]}
    for alias in ["piano", "keys"]:
        harmony["instrument"] = alias
        lead, accompaniment = arrange(src, roster)
        assert lead["instrument"] == "vocals" and lead["role"] == "hook" and lead["required"]
        assert accompaniment["instrument"] == "keys"
        assert accompaniment["source_instrument"] == alias


def test_band_live_guitar_keys_switch() -> None:
    roster = profile("band-live")
    assert [p["instrument"] for p in roster["players"]] == [
        "vocals",
        "guitar",
        "keys",
        "bass",
        "drums",
    ]
    switcher, keyboardist = roster["players"][1:3]
    assert switcher["range"][1] == 85
    assert switcher["switch_rest_bars"] == 1
    assert [s["instrument"] for s in switcher["alternates"]] == ["keys"]
    assert keyboardist["alternates"][0]["equipment"] == "MiniFreak"
    source = {
        "title": "Live instrument switch",
        "tempo": 120,
        "phrases": [
            {**phrase("riff", 1, [[64], [], [], []], "hook"), "instrument": "guitar"},
            {**phrase("chords-a", 3, [[60, 64, 67], [], [], []], "harmony"), "instrument": "keys"},
            {
                **phrase("chords-b", 3, [[65, 69, 72], [], [], []], "harmony"),
                "instrument": "keys 2",
            },
        ],
    }
    rows = arrange(source, roster)
    assert [(r["bar"], r["instrument"]) for r in rows if r["player"] == switcher["id"]] == [
        (1, "guitar"),
        (3, "keys"),
    ]


def test_fast_melody_reduction_keeps_first_attack_of_each_beat() -> None:
    roster = profile("two-keys")
    player = roster["players"][1]
    roster["players"] = [player]
    player.update(level=1, roles=["melody"], range=[48, 84])
    cells = [[60], [72], [], [64], [65], [77], [67], [79]]
    line = {**phrase("busy", 1, cells), "level": 5}
    source = {"title": "Fast lead", "tempo": 240, "steps_per_beat": 2, "phrases": [line]}
    novice = arrange(source, roster)[0]
    assert novice["cells"] == [[60], [], [], [64], [65], [], [67], []]
    player["level"] = 5
    assert arrange(source, roster)[0]["cells"] == cells


@pytest.mark.parametrize(
    "measurement,value,effect",
    [
        ("delay_candidate_ms", 240, "delay"),
        ("amplitude_modulation_hz", 4, "modulation"),
        ("decay_20db_seconds", 0.55, "reverb"),
    ],
)
def test_audition_uses_declared_performer_and_cue_boundaries(
    tmp_path: Path, measurement: str, value: float, effect: str
) -> None:
    import soundfile as sf

    roster = profile("two-guitars")
    guitar = roster["players"][0]
    guitar.update(available_effects=[effect], processor="Test rig", roles=["melody"])
    keys = roster["players"][2]
    keys.update(roles=["harmony"])
    roster["players"] = [guitar, keys]
    sounding = phrase("lead", 1, [[64], [], [], []])
    sounding["effects"] = {measurement: value}
    chords = phrase("chords", 1, [[], [], [60, 67], []], "harmony")
    chords["effects"] = {measurement: value}
    source = {
        "title": "Effects rehearsal",
        "tempo": 120,
        "phrases": [
            sounding,
            chords,
            phrase("next", 2, [[67], [], [], []]),
        ],
    }
    render_arrangement(source, roster, tmp_path)
    dry, rate = sf.read(tmp_path / "guide.wav", dtype="int16")
    wet, wet_rate = sf.read(tmp_path / "guide-effects.wav", dtype="int16")
    assert rate == wet_rate and dry.shape == wet.shape
    assert np.max(np.abs(wet[:rate].astype(np.int32) - dry[:rate])) > 100
    assert np.array_equal(dry[rate * 2 :], wet[rate * 2 :])
    assert np.abs(wet.astype(np.int32)).max() <= 0.971 * 32767
    cues = (tmp_path / "cues.md").read_text()
    assert f"Engage {effect} on Test rig" in cues and "guide-effects.wav" in cues
    # Removing unconfigured keyboard evidence must leave every audition sample identical.
    chords.pop("effects")
    render_arrangement(source, roster, tmp_path)
    same, _ = sf.read(tmp_path / "guide-effects.wav", dtype="int16")
    assert np.array_equal(same, wet)
    guitar.pop("available_effects")
    render_arrangement(source, roster, tmp_path)
    assert not (tmp_path / "guide-effects.wav").exists()
    unchanged, _ = sf.read(tmp_path / "guide.wav", dtype="int16")
    assert np.array_equal(unchanged, dry)
    assert "No effect audition was generated" in (tmp_path / "cues.md").read_text()


def test_engraved_spans_preserve_partial_chord_ties_and_rearticulation() -> None:
    from arrangement.score.notation import score_xml

    roster = profile("two-keys")
    roster["players"] = [roster["players"][2]]
    roster["players"][0]["level"] = 3
    chord = [60, 64]
    notes = [chord] * 8 + [[60, 67]] * 8
    first = phrase("sustain", 1, notes, "harmony")
    first["continuations"] = [[], *[chord] * 7, [60], *[[60, 67]] * 7]
    second = phrase("answer", 2, [[60, 67]] * 4 + [[60, 67]] * 4 + [[]] * 8, "harmony")
    second["continuations"] = [[60, 67]] * 4 + [[]] + [[60, 67]] * 3 + [[]] * 8
    source = {
        "title": "Readable rhythm",
        "tempo": 104,
        "steps_per_beat": 4,
        "phrases": [first, second],
    }
    rows = arrange(source, roster)
    tracks = list(parts(source, roster, rows))
    xml = ET.fromstring(score_xml("Readable rhythm", 104, tracks, rows, source))
    measures = xml.findall("part/measure")
    for measure in measures:
        assert len(measure.findall("note/rest[@measure='yes']")) == 1
    upper = [[n for n in m.findall("note") if n.findtext("staff") == "1"] for m in measures]
    assert [n.findtext("type") for n in upper[0]] == ["half"] * 4
    assert [n.findtext("type") for n in upper[1]] == ["quarter"] * 4 + ["half"]
    assert [[t.get("type") for t in n.findall("tie")] for n in upper[0]] == [
        ["start"],
        [],
        ["stop", "start"],
        ["start"],
    ]
    assert [[t.get("type") for t in n.findall("tie")] for n in upper[1]] == [
        ["stop"],
        ["stop"],
        [],
        [],
        [],
    ]
    song = mido.MidiFile(file=io.BytesIO(midi(104, tracks, rows, source)))
    assert [m.note for m in song if m.type == "note_on"] == [60, 64, 67, 60, 67]


def test_protected_attack_clock_and_bass_fingering() -> None:
    roster = profile("six-two-guitars")
    data = [
        ("vox", "melody", "vocals", [[65], [64], [65], [64]]),
        ("kit", "drums", "drums", [[36, 42], [42], [38, 42], [42]]),
        ("riff", "hook", "guitar", [[60], [60], [62], [60]]),
        ("low", "bass", "bass", [[29, 53], [29], [31], [29]]),
    ]
    source: Record = {
        "title": "Syncopated ensemble",
        "tempo": 132,
        "steps_per_beat": 4,
        "phrases": [
            {**phrase(name, 1, notes + [[]] * 12, role), "instrument": family, "level": 5}
            for name, role, family, notes in data
        ],
    }
    rows = arrange(source, roster)
    tracks = list(parts(source, roster, rows))
    song = mido.MidiFile(file=io.BytesIO(midi(132, tracks, rows, source)))
    for row, (_, _, family, notes) in zip(rows, data):
        assert row["instrument"] == family
        expected = [[29], [29], [31], [29]] if family == "bass" else notes
        track = next(t for t in song.tracks if t.name == row["player"])
        attacks = []
        tick = 0
        for message in track:
            tick += message.time
            if message.type == "note_on":
                attacks.append((tick, message.note))
        assert attacks == [
            (i * song.ticks_per_beat // 4, n) for i, pitches in enumerate(expected) for n in pitches
        ]
    from arrangement.score.notation import score_xml

    score = ET.fromstring(score_xml(source["title"], 132, tracks, rows, source))
    drum_notes = score.findall("part[last()]/measure/note[instrument]")
    mapping = {
        m.get("id"): int(m.findtext("midi-unpitched", "0")) - 1
        for m in score.findall(".//midi-instrument")
    }
    assert [mapping[n.find("instrument").get("id")] for n in drum_notes] == [36, 42, 42, 38, 42, 42]  # type: ignore[union-attr]


def test_residual_keys_rest_and_backing_singer_coverage() -> None:
    roster = profile("six-two-guitars")
    guitar_rest = {**phrase("g-rest", 1, [[]] * 4, "pulse"), "instrument": "guitar"}
    secondary = {
        **phrase("second", 1, [[67]] * 4, "backing"),
        "instrument": "vocal harmony candidate",
        "required": False,
    }
    source = {
        "title": "Strings interlude",
        "tempo": 160,
        "phrases": [
            guitar_rest,
            {
                **phrase("quiet-piano", 1, [[], [], [], [70]], "harmony"),
                "instrument": "piano",
                "required": False,
                "importance": 0.2,
            },
            {
                **phrase("strings", 1, [[60, 67]] * 4, "harmony"),
                "instrument": "other_2",
                "importance": 0.8,
            },
            {**phrase("lead", 1, [[72]] * 4), "instrument": "vocals"},
            secondary,
        ],
    }
    for singing in (False, True):
        if singing:
            roster["players"][2].update(
                can_sing_backing=True, backing_range=[48, 72], backing_level=3
            )
        rows = {r["phrase"]: r for r in arrange(source, roster)}
        assert all(r["instrument"] != "guitar" for r in rows.values())
        assert (
            rows["strings"]["instrument"] == "keys" and rows["strings"]["cells"] == [[60, 67]] * 4
        )
        assert rows["lead"]["player"] == "Vocals"
        assert rows["second"]["owner"] == ("Guitar 2" if singing else None)


def test_supplied_marks_and_estimates_reach_score_and_player_sheets(tmp_path: Path) -> None:
    guitar = profile("six-two-guitars")["players"][1]
    vocals = profile("six-two-guitars")["players"][0]
    lyric = {
        **phrase("line", 1, [[70], [69], [], []]),
        "instrument": "vocals",
        "lyrics": ["Sing", "on", None, None],
    }
    source = {
        "title": "Chart markings",
        "tempo": 120,
        "phrases": [
            lyric,
            {
                **phrase("color", 1, [[58], [], [60], []], "pulse"),
                "instrument": "guitar",
                "effects": ["Wah pedal"],
            },
            {
                **phrase("last", 2, [[60], [60], [60], [60]], "pulse"),
                "continuations": [[], [60], [60], [60]],
                "instrument": "guitar",
            },
        ],
        "key": "Bb minor",
        "key_candidate": "F major",
        "sections": [{"start_bar": 1, "name": "Intro"}, {"start_bar": 2, "name": "Coda"}],
        "roadmap": [{"bar": 2, "label": "Second ending"}],
        "fermatas": [{"bar": 2, "step": 3}],
        "chords": [
            {"bar": 1, "symbol": "Bbm"},
            {"bar": 1, "step": 2, "symbol": "F/C"},
            {"bar": 2, "symbol": "G(no3)"},
        ],
        "chord_candidates": [{"start": 0.0, "end": 2.0, "symbol": "D#m", "track": "other"}],
    }
    render_arrangement(source, {"name": "Duo", "players": [guitar, vocals]}, tmp_path)
    for target in ["score", "parts/P1", "parts/P1.tab", "parts/P2"]:
        root = ET.parse(tmp_path / (target + ".musicxml"))
        assert root.findtext(".//key/fifths") == "-5"
        assert root.findtext(".//harmony/bass/bass-step") == "C"
        assert root.findtext(".//harmony/offset") == "2"
        assert root.findtext(".//harmony/degree/degree-type") == "subtract"
        assert root.find(".//fermata") is not None
        assert [r.text for r in root.findall(".//rehearsal")] == [
            "R1 Intro",
            "R2 Coda",
            "Second ending",
        ]
        assert root.find(".//repeat") is None
        if target != "parts/P2":
            assert "Source cue: Wah pedal" in [r.text for r in root.findall(".//words")]
    assert [n.text for n in ET.parse(tmp_path / "parts/P2.musicxml").findall(".//lyric/text")] == [
        "Sing",
        "on",
    ]
    tab_text = PdfReader(tmp_path / "parts/P1.tab.pdf").pages[0].extract_text()
    for cue in ["R2 Coda", "F/C", "fermata", "Wah pedal", "Second ending"]:
        assert cue in tab_text
    from arrangement.score.notation import score_xml

    source.pop("chords")
    source.pop("key")
    source.pop("fermatas")
    source.pop("roadmap")
    roster = {"name": "Duo", "players": [guitar, vocals]}
    rows = arrange(source, roster)
    score = ET.fromstring(
        score_xml("Estimated", 120, list(parts(source, roster, rows)), rows, source)
    )
    assert score.findtext(".//key/fifths") == "-1"
    assert score.find(".//harmony[@type='implied']/kind[@text='m?']") is not None
    assert "Estimated key: F major" in [r.text for r in score.findall(".//words")]
    assert score.find(".//fermata") is None


def test_cue_sheet_names_local_fermatas_without_repeating_ensemble_holds() -> None:
    from arrangement.score.export import cue_sheet

    source = {
        "title": "Holds",
        "tempo": 120,
        "phrases": [{**phrase("line", 1, [[60]] * 4), "fermatas": [1, 3]}],
        "fermatas": [{"bar": 1, "step": 3}],
    }
    row = {
        "status": "assigned",
        "bar": 1,
        "phrase": "line",
        "player": "Lead",
        "instrument": "guitar",
    }
    sheet = cue_sheet(source, [row], [])
    assert "Bar 1: Lead — step 2: fermata" in sheet
    assert sheet.count("step 4: fermata") == 1
    assert "Lead — step 4: fermata" not in sheet


def test_estimated_chord_spelling_tracks_local_keys_across_exports(tmp_path: Path) -> None:
    from music21 import converter, harmony

    candidates = ["Dbm/Ab", "Ab", "B/E", "Dbm/Ab", "F/Bb", "C/F", "Dbm/Ab", "Bb7/Eb", "D#/G#"]
    expected = ["C#m/G#", "G#", "Cb/Fb", "C#m/G#", "E#/A#", "B#/E#", "Dbm/Ab", "A#7/D#", "Eb/Ab"]
    pitches = [(1, 8), (8, 8), (11, 4), (1, 8), (5, 10), (0, 5), (1, 8), (10, 3), (3, 8)]
    source: Record = {
        "title": "Changing keys",
        "tempo": 120,
        "phrases": [
            phrase(f"line-{bar}", bar, [[60], [], [], []]) for bar in range(1, len(candidates) + 1)
        ],
        "key_candidate": "F# major",
        "local_key_candidates": [
            {"start_bar": 1, "end_bar": 2, "name": "C# minor"},
            {"start_bar": 3, "end_bar": 3, "name": "Cb major"},
            {"start_bar": 5, "end_bar": 5, "name": "F# major"},
            {"start_bar": 6, "end_bar": 7, "name": "C# major"},
            {"start_bar": 8, "end_bar": 8, "name": "Db minor"},
            {"start_bar": 9, "end_bar": 9, "name": "D# major"},
        ],
        "chords": [{"bar": 7, "symbol": "Dbm/Ab"}],
        "ensemble_chord_candidates": [
            {"bar": bar, "through_bar": bar, "step": 0, "symbol": symbol}
            for bar, symbol in enumerate(candidates, 1)
            if bar != 6
        ],
        "chord_candidates": [{"start": 10.0, "end": 12.0, "symbol": candidates[5]}],
    }
    original = json.dumps(source)
    roster = {"name": "Guitar", "players": [profile("six-two-guitars")["players"][1]]}
    render_arrangement(source, roster, tmp_path)
    assert json.dumps(source) == original

    for name in ("score", "parts/P1", "parts/P1.tab"):
        path = tmp_path / (name + ".musicxml")
        xml = ET.parse(path)
        assert xml.findtext(".//measure[@number='8']/attributes/key/fifths") == "4"
        assert xml.findtext(".//measure[@number='9']/attributes/key/fifths") == "-3"
        words = [node.text for node in xml.findall(".//words")]
        assert "Estimated key: Eb major" in words
        assert "Estimated key: D# major" not in words
        elements = xml.findall(".//harmony")
        accidental = {"0": "", "1": "#", "-1": "b"}
        symbols = []
        for chord in elements:
            root = (
                chord.findtext("root/root-step", "")
                + accidental[chord.findtext("root/root-alter", "0")]
            )
            bass = chord.findtext("bass/bass-step")
            suffix = accidental[chord.findtext("bass/bass-alter", "0")]
            kind = chord.find("kind")
            assert kind is not None
            symbols.append(
                root + kind.attrib["text"].removesuffix("?") + ("/" + bass + suffix if bass else "")
            )
        assert symbols == expected
        assert [item.get("type") for item in elements] == ["implied"] * 6 + ["explicit"] + [
            "implied"
        ] * 2
    parsed = converter.parse(tmp_path / "score.musicxml")
    chords = parsed.recurse().getElementsByClass(harmony.ChordSymbol)
    assert [(item.root().pitchClass, item.bass().pitchClass) for item in chords] == pitches

    assert len(PdfReader(tmp_path / "score.pdf").pages) > 0
    tab_text = "\n".join(p.extract_text() for p in PdfReader(tmp_path / "parts/P1.tab.pdf").pages)
    cues = (tmp_path / "cues.md").read_text()
    for symbol in expected:
        assert symbol in tab_text and symbol in cues
    assert "Estimated key: Eb major" in tab_text and "Estimated key: Eb major" in cues
    timing_only = {key: source[key] for key in ("title", "tempo", "phrases")}
    rows = arrange(timing_only, roster)
    assert (tmp_path / "guide.mid").read_bytes() == midi(
        source["tempo"], list(parts(timing_only, roster, rows)), rows, timing_only
    )


@pytest.mark.parametrize(
    ("key", "symbol", "expected"),
    [
        (None, "Ab/F#", "Ab/F#"),
        ("C major", "Ab/F#", "Ab/F#"),
        ("F major", "F#/B", "Gb/B"),
        ("Bb minor", "F#/A", "Gb/A"),
        ("A minor", "Ab/F#", "Ab/F#"),
        ("A# minor", "C/F", "B#/E#"),
        ("G# major", "Ab/G", "Ab/G"),
        ("D# major", "F#/C#", "Gb/Db"),
        ("Db minor", "Dbm/Ab", "C#m/G#"),
    ],
)
def test_estimated_chord_spelling_uses_global_key_or_existing_symbol(
    key: str | None, symbol: str, expected: str
) -> None:
    from arrangement.score.clock import ScoreClock
    from arrangement.score.markings import ChordMark, ScoreMarkings

    source = {
        "tempo": 120,
        "key": key,
        "ensemble_chord_candidates": [{"bar": 1, "through_bar": 1, "step": 0, "symbol": symbol}],
    }
    marks = ScoreMarkings(source, ScoreClock.from_source(source, 1))
    assert marks.chords[1] == [ChordMark(0, expected, True, "ensemble")]


@pytest.mark.parametrize("field", ["key", "key_candidate"])
def test_d_sharp_major_chart_uses_e_flat_major_chord_spelling(field: str) -> None:
    from arrangement.score.clock import ScoreClock
    from arrangement.score.markings import ScoreMarkings

    symbols = ["Cm", "Eb", "Ab", "Bb"]
    source = {
        "tempo": 120,
        field: "D# major",
        "chords": [{"bar": 2, "symbol": "D#m/G#"}],
        "ensemble_chord_candidates": [
            {"bar": 1, "through_bar": 1, "step": step, "symbol": symbol}
            for step, symbol in enumerate(symbols)
        ],
    }
    marks = ScoreMarkings(source, ScoreClock.from_source(source, 2))
    assert [mark.symbol for mark in marks.chords[1]] == symbols
    assert [mark.symbol for mark in marks.chords[2]] == ["D#m/G#"]
    assert marks.key_label(1) == ("Key: D# major" if field == "key" else "Estimated key: Eb major")
    assert source[field] == "D# major"


@pytest.mark.parametrize("mode", ["major", "minor"])
@pytest.mark.parametrize(
    "tonic", [step + accidental for step in "ABCDEFG" for accidental in ("", "#", "b")]
)
def test_diatonic_chord_roots_and_basses_match_every_printed_key(tonic: str, mode: str) -> None:
    from music21 import converter, harmony, key, pitch

    from arrangement.score.markings import key_signature
    from arrangement.score.notation import score_xml

    name = f"{tonic} {mode}"
    signature = key_signature(name)
    assert signature is not None
    fifths, _ = signature
    printed_key = key.KeySignature(fifths).asKey(mode)
    assert printed_key.tonic.pitchClass == pitch.Pitch(tonic.replace("b", "-")).pitchClass
    roots = printed_key.pitches[:7]
    basses = roots[1:] + roots[:1]
    input_names = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")
    source: Record = {
        "title": "Diatonic harmony",
        "tempo": 120,
        "beats_per_bar": 7,
        "key_candidate": name,
        "phrases": [phrase("line", 1, [[60], [], [], [], [], [], []])],
        "ensemble_chord_candidates": [
            {
                "bar": 1,
                "through_bar": 1,
                "step": step,
                "symbol": f"{input_names[root.pitchClass]}/{input_names[bass.pitchClass]}",
            }
            for step, (root, bass) in enumerate(zip(roots, basses))
        ],
    }
    roster = {"name": "Guitar", "players": [profile("six-two-guitars")["players"][1]]}
    rows = arrange(source, roster)
    xml = score_xml(
        source["title"], source["tempo"], list(parts(source, roster, rows)), rows, source
    )
    tree = ET.fromstring(xml)
    assert tree.findtext(".//key/fifths") == str(fifths)
    assert tree.findtext(".//key/mode") == mode
    parsed = converter.parseData(xml.decode(), format="musicxml")
    chords = parsed.recurse().getElementsByClass(harmony.ChordSymbol)
    assert [(chord.root().name, chord.bass().name) for chord in chords] == [
        (root.name, bass.name) for root, bass in zip(roots, basses)
    ]
    assert [(chord.root().pitchClass, chord.bass().pitchClass) for chord in chords] == [
        (root.pitchClass, bass.pitchClass) for root, bass in zip(roots, basses)
    ]
    printed_tonic = printed_key.tonic.name.replace("-", "b")
    assert f"Estimated key: {printed_tonic} {mode}" in [
        node.text for node in tree.findall(".//words")
    ]


def test_named_guitar_sources_keep_identity_and_tacets() -> None:
    roster = profile("six-two-guitars")
    roster["players"] = roster["players"][1:3]
    material = [
        {**phrase("second", 1, [[55], [], [57], []], "pulse"), "instrument": "guitar_2"},
        {**phrase("first", 1, [[62], [64], [], []], "pulse"), "instrument": "guitar_1"},
        {**phrase("first-rest", 2, [[]] * 4, "pulse"), "instrument": "guitar_1"},
        {**phrase("second-continues", 2, [[57], [], [57], []], "pulse"), "instrument": "guitar_2"},
        {**phrase("color", 2, [[69]] * 4, "harmony"), "instrument": "other", "required": False},
    ]
    rows = arrange({"title": "Two guitar tracks", "tempo": 112, "phrases": material}, roster)
    assert [r["player"] for r in rows] == ["Guitar 2", "Guitar 1", None, "Guitar 2", None]


@pytest.mark.parametrize("bars", [9, 17], ids=["inline", "subprocess"])
def test_held_estimated_chords_are_respelled_at_key_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bars: int
) -> None:
    from unittest.mock import Mock

    import resvg_py

    from arrangement.score import raster
    from arrangement.score.clock import ScoreClock
    from arrangement.score.markings import ScoreMarkings

    source: Record = {
        "title": "Held chords",
        "tempo": 120,
        "phrases": [phrase(f"line-{bar}", bar, [[60], [], [], []]) for bar in range(1, bars + 1)],
        "local_key_candidates": [
            {"start_bar": bar, "end_bar": bar, "name": key}
            for bar, key in enumerate(
                (
                    "B major",
                    None,
                    "Eb major",
                    "F# major",
                    "Ab major",
                    "D# major",
                    "B major",
                    "Eb major",
                    "B major",
                ),
                1,
            )
            if key is not None
        ],
        "chords": [{"bar": 5, "symbol": "C#/G#"}],
        "ensemble_chord_candidates": [
            {"bar": 1, "through_bar": 9, "step": 2, "symbol": "Eb/Bb"},
            {"bar": 7, "through_bar": 9, "step": 0, "symbol": "Ab/Eb"},
            {"bar": 7, "through_bar": 7, "step": 0, "symbol": "A/E"},
            {"bar": 8, "through_bar": 8, "step": 2, "symbol": "Bb/F"},
        ],
    }
    original = json.dumps(source)
    roster = {"name": "Guitar", "players": [profile("six-two-guitars")["players"][1]]}
    rasterize = Mock(wraps=resvg_py.svg_to_bytes)
    monkeypatch.setattr(resvg_py, "svg_to_bytes", rasterize)
    trace = tmp_path / "raster-input.jsonl"
    worker = tmp_path / "trace_raster.py"
    worker.write_text(
        "import json\n"
        "from runpy import run_path\n"
        "import resvg_py\n"
        "original = resvg_py.svg_to_bytes\n"
        "def capture(**kwargs):\n"
        f"    with open({str(trace)!r}, 'a') as output:\n"
        "        output.write(json.dumps(kwargs['svg_string']) + '\\n')\n"
        "    return original(**kwargs)\n"
        "resvg_py.svg_to_bytes = capture\n"
        f"run_path({raster.__file__!r}, run_name='__main__')\n"
    )
    monkeypatch.setattr(raster, "__file__", str(worker))
    review = render_arrangement(source, roster, tmp_path)
    assert json.dumps(review["source"]) == json.dumps(source) == original
    marks = ScoreMarkings(source, ScoreClock.from_source(source, bars))
    expected = {
        1: [(2, "D#/A#", True)],
        2: [(0, "Eb/Bb", True)],
        4: [(0, "D#/A#", True)],
        5: [(0, "C#/G#", False)],
        7: [(0, "G#/D#", True), (0, "A/E", True)],
        8: [(0, "Ab/Eb", True), (2, "Bb/F", True)],
    }
    assert {
        bar: [(mark.step, mark.symbol, mark.estimated) for mark in chords]
        for bar, chords in marks.chords.items()
    } == expected

    for part in ("score", "parts/P1", "parts/P1.tab"):
        xml = ET.parse(tmp_path / f"{part}.musicxml")
        assert [
            int(measure.attrib["number"])
            for measure in xml.findall(".//measure")
            for _ in measure.findall("harmony")
        ] == [1, 2, 4, 5, 7, 7, 8, 8]
        for bar in (2, 4, 8):
            chord = xml.find(f".//measure[@number='{bar}']/harmony")
            assert chord is not None and chord.get("type") == "implied"
            assert chord.find("offset") is None
        assert xml.findtext(".//measure[@number='8']/harmony[2]/offset") == "2"
    svg_pages = (
        [call.kwargs["svg_string"] for call in rasterize.call_args_list]
        if bars == 9
        else [json.loads(line) for line in trace.read_text().splitlines()]
    )
    assert len(svg_pages) == (2 if bars == 9 else 4)
    for label in ("Eb/Bb?", "Ab/Eb?"):
        assert sum(label in page for page in svg_pages) >= 2
    assert PdfReader(tmp_path / "score.pdf").pages
    assert PdfReader(tmp_path / "parts/P1.pdf").pages
    tab = "\n".join(page.extract_text() for page in PdfReader(tmp_path / "parts/P1.tab.pdf").pages)
    assert "Step 1: Eb/Bb?" in tab and "Step 1: Ab/Eb?" in tab
    cues = (tmp_path / "cues.md").read_text()
    assert "Bar 2: Local key uncertain / step 1: Eb/Bb (estimate)" in cues
    assert "step 1: Ab/Eb (estimate) / step 3: Bb/F (estimate)" in cues

    timing_only = {key: source[key] for key in ("title", "tempo", "phrases")}
    rows = arrange(timing_only, roster)
    assert (tmp_path / "guide.mid").read_bytes() == midi(
        source["tempo"], list(parts(timing_only, roster, rows)), rows, timing_only
    )


@pytest.mark.parametrize("change_key", [False, True], ids=["same-key", "key-change"])
def test_real_bass_anticipation_preserves_both_chord_starts(
    tmp_path: Path, change_key: bool
) -> None:
    from acoustic.harmony_map import apply_harmony_map

    source: Record = {
        "title": "Bass anticipation",
        "tempo": 120,
        "steps_per_beat": 2,
        "key_candidate": "D major",
        "timeline": [],
        "phrases": [],
        "tracks": [{"name": "bass", "events": []}],
    }
    bass_lines = ([36] * 6 + [38] * 2, [38] * 8)
    piano_lines = ([[60, 64, 67]] * 6 + [[62, 66]] * 2, [[59, 66]] * 8)
    for bar, (bass, piano) in enumerate(zip(bass_lines, piano_lines), 1):
        start = (bar - 1) * 2
        times = [start + step / 4 for step in range(8)]
        source["timeline"].append(
            {"bar": bar, "start": start, "end": start + 2, "cell_starts": times}
        )
        source["phrases"].extend(
            [
                {
                    **phrase(f"bass-{bar}", bar, [[pitch] for pitch in bass], "pulse"),
                    "instrument": "bass",
                    "relative_bar_db": -18 if bar == 2 else 0,
                },
                {**phrase(f"piano-{bar}", bar, piano, "harmony"), "instrument": "piano"},
            ]
        )
        source["tracks"][0]["events"].extend(
            {"start": time, "mix_pitch_contrast_db": {str(pitch): 12}}
            for time, pitch in zip(times, bass)
        )
    apply_harmony_map(source)
    assert [
        (c["bar"], c["step"], c["symbol"], c["through_bar"])
        for c in source["ensemble_chord_candidates"]
    ] == [(1, 0, "C", 1), (1, 6, "D", 1), (1, 6, "Bm/D", 2)]
    if change_key:
        source["local_key_candidates"] = [
            {"start_bar": 1, "end_bar": 1, "name": "D major"},
            {"start_bar": 2, "end_bar": 2, "name": "Cb major"},
        ]

    roster = {"name": "Guitar", "players": [profile("six-two-guitars")["players"][1]]}
    render_arrangement(source, roster, tmp_path)
    for part in ("score", "parts/P1", "parts/P1.tab"):
        xml = ET.parse(tmp_path / f"{part}.musicxml")
        starts = xml.findall(".//measure[@number='1']/harmony")
        assert [
            (
                chord.findtext("root/root-step"),
                chord.findtext("kind"),
                chord.findtext("bass/bass-step"),
                chord.findtext("offset"),
            )
            for chord in starts
        ] == [
            ("C", "major", None, None),
            ("D", "major", None, "28800"),
            ("B", "minor", "D", "28800"),
        ]
        repeat = xml.findall(".//measure[@number='2']/harmony")
        if change_key:
            assert len(repeat) == 1
            assert repeat[0].findtext("root/root-step") == "C"
            assert repeat[0].findtext("root/root-alter") == "-1"
            assert repeat[0].findtext("kind") == "minor"
            assert repeat[0].findtext("bass/bass-step") == "D"
            assert repeat[0].find("offset") is None
        else:
            assert not repeat

    tab = "\n".join(page.extract_text() for page in PdfReader(tmp_path / "parts/P1.tab.pdf").pages)
    cues = (tmp_path / "cues.md").read_text()
    assert "Step 7: D? | Step 7: Bm/D?" in " ".join(tab.split())
    assert "step 7: D (estimate) / step 7: Bm/D (estimate)" in cues
    assert ("Step 1: Cbm/D?" in tab) == change_key
    assert ("step 1: Cbm/D (estimate)" in cues) == change_key


def test_key_change_uses_last_chord_when_shared_start_and_end_tie() -> None:
    from arrangement.score.clock import ScoreClock
    from arrangement.score.markings import ChordMark, ScoreMarkings

    source = {
        "tempo": 120,
        "local_key_candidates": [
            {"start_bar": 1, "end_bar": 1, "name": "B major"},
            {"start_bar": 2, "end_bar": 2, "name": "Eb major"},
        ],
        "ensemble_chord_candidates": [
            {"bar": 1, "through_bar": 2, "step": 2, "symbol": "Eb/Bb"},
            {"bar": 1, "through_bar": 2, "step": 2, "symbol": "Ab/Eb"},
        ],
    }
    marks = ScoreMarkings(source, ScoreClock.from_source(source, 2))
    assert marks.chords[1] == [
        ChordMark(2, "D#/A#", True, "ensemble"),
        ChordMark(2, "G#/D#", True, "ensemble"),
    ]
    assert marks.chords[2] == [ChordMark(0, "Ab/Eb", True, "ensemble (key respelling)")]
