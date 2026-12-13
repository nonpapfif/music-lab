import io
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

import mido
import pytest

from arrangement.allocation import arrange, parts
from arrangement.domain import InstrumentSetup, Record
from arrangement.engine import render_arrangement
from arrangement.guitar_voicing import voice
from arrangement.score.clock import ScoreClock
from arrangement.score.playback import midi


def guitarist(name: str) -> Record:
    return {
        "id": name,
        "instrument": "guitar",
        "level": 3,
        "polyphony": 4,
        "range": [40, 88],
        "roles": ["pulse"],
        "simplify": True,
    }


def phrase(bar: int, cells: list[list[int]], holds: list[list[int]] | None = None) -> Record:
    return {
        "id": f"g-{bar}",
        "bar": bar,
        "instrument": "guitar",
        "role": "pulse",
        "level": 2,
        "required": True,
        "cells": cells,
        "continuations": holds or [[] for _ in cells],
    }


def events(song: mido.MidiFile) -> Counter[tuple[int, str, int]]:
    result: Counter[tuple[int, str, int]] = Counter()
    for track in song.tracks:
        tick = 0
        for message in track:
            tick += message.time
            if message.type in {"note_on", "note_off"}:
                result[tick, message.type, message.note] += 1
    return result


def test_split_does_not_transfer_generic_fret_to_limited_guitar() -> None:
    source = {"title": "High dyad", "tempo": 120, "phrases": [phrase(1, [[83, 85]] * 4)]}
    generic = guitarist("Generic")
    row = arrange(source, {"name": "Solo", "players": [generic]})[0]
    assert row["technique"][0]["string_fret"][0] == [2, 24]
    limited = InstrumentSetup.from_record(
        {**guitarist("Live"), "model": "Fender Miyavi Telecaster", "range": [40, 85]}
    )
    clock = ScoreClock.from_source(source, 1)
    assert voice(row, [[83]] * 4, "Live", limited, clock) is None


def test_live_voicing_round_trip_keeps_tied_and_rearticulated_pitches(tmp_path: Path) -> None:
    line = phrase(2, [[52, 64], [52, 65], [52, 67], [52, 65]], [[52], [52], [52], [52]])
    source = {
        "title": "Two guitarists",
        "tempo": 112,
        "phrases": [
            phrase(1, [[], [], [], [52]]),
            line,
            phrase(3, [[65], [65], [], []], [[65], [], [], []]),
        ],
    }
    solo = {"name": "Solo", "players": [guitarist("Guitar")]}
    roster = {"name": "Duo", "players": [*solo["players"], guitarist("Partner")]}
    solo_rows = arrange(source, solo)
    before = mido.MidiFile(
        file=io.BytesIO(midi(112, list(parts(source, solo, solo_rows)), solo_rows, source))
    )
    report = render_arrangement(source, roster, tmp_path)
    after = mido.MidiFile(tmp_path / "guide.mid")
    assert events(after) == events(before)
    assert events(after)[7 * after.ticks_per_beat, "note_on", 65] == 1
    assert events(after)[8 * after.ticks_per_beat, "note_on", 65] == 0
    assert events(after)[9 * after.ticks_per_beat, "note_on", 65] == 1
    by_player = {r["player"]: r for r in report["decisions"] if r["phrase"] == "g-2"}
    assert set(by_player) == {"Guitar", "Partner"}
    assert all(
        r["phrase"] == "g-2" and r["source_cells"] == line["cells"] for r in by_player.values()
    )
    assert len({r["arranged_voice"] for r in by_player.values()}) == 2
    assert report["allocation"]["assigned_source_phrases"] == 3
    assert report["allocation"]["assigned_performer_phrases"] == 4
    for index, player in enumerate(("Guitar", "Partner"), 1):
        xml = ET.parse(tmp_path / f"parts/P{index}.tab.musicxml")
        bar = xml.find(".//part/measure[@number='2']")
        assert bar is not None
        assert "live voicing of one guitar source" in " ".join(bar.itertext())
        playable = sum(
            len(c) - len(h)
            for c, h in zip(by_player[player]["cells"], by_player[player]["continuations"])
        )
        assert (
            len(
                [
                    n
                    for n in bar.findall("note")
                    if n.find("pitch") is not None and n.find("tie[@type='stop']") is None
                ]
            )
            == playable
        )


@pytest.mark.parametrize(
    "cells,split",
    [
        ([[48, 55], [50, 57], [52, 59], [53, 60]], False),
        ([[48, 55, 60], [], [], []], False),
        ([[48], [50], [52], [53]], False),
        ([[48, 64], [48, 65], [50, 62], [50, 64]], True),
    ],
)
def test_independent_motion_without_splitting_parallel_or_isolated_chords(
    cells: list[list[int]], split: bool
) -> None:
    source = {"title": "Independent motion", "tempo": 100, "phrases": [phrase(1, cells)]}
    roster = {"name": "Duo", "players": [guitarist("Guitar"), guitarist("Partner")]}
    rows = arrange(source, roster)
    assert (len(rows) == 2) is split


def test_numbered_sources_busy_players_and_alternate_resources() -> None:
    line = phrase(1, [[48, 64], [48, 65], [50, 62], [50, 64]])
    source: Record = {"title": "Constraints", "tempo": 100, "phrases": [line]}
    main, spare = guitarist("Guitar"), guitarist("Partner")
    roster = {"name": "Duo", "players": [main, spare]}
    main.update(
        roles=["unused"],
        processor="Original pedalboard",
        alternates=[
            {
                "instrument": "guitar",
                "roles": ["pulse"],
                "processor": "Alternate pedalboard",
                "available_effects": ["reverb"],
            }
        ],
    )
    rows = arrange(source, roster)
    original = next(r for r in rows if r["player"] == "Guitar")
    assert (
        len(rows) == 2
        and original["processor"] == "Alternate pedalboard"
        and original["available_effects"] == ["reverb"]
    )
    main["equipment"] = spare["equipment"] = "Shared guitar"
    assert len(arrange(source, roster)) == 1
    main.pop("equipment")
    spare.pop("equipment")
    spare.update(switch_rest_bars=1, alternates=[{"instrument": "synth", "roles": ["harmony"]}])
    source["phrases"].append(
        {**phrase(2, [[72], [], [], []]), "role": "harmony", "instrument": "synth"}
    )
    assert len(arrange(source, roster)) == 2
    source["phrases"].pop()
    line["instrument"] = "guitar_1"
    assert len(arrange(source, roster)) == 1
    line["instrument"] = "guitar"
    source["phrases"].append({**phrase(1, [[]] * 4), "id": "guitar-rest", "instrument": "guitar_2"})
    assert len(arrange(source, roster)) == 2


@pytest.mark.parametrize("restriction", [{"range": [70, 85]}, {"level": 1}])
def test_independent_riff_needs_a_spare_who_can_play_it(restriction: Record) -> None:
    cells = [[48, 64], [48, 65], [50, 62], [50, 64]] * 2
    source = {
        "title": "Counterpoint",
        "tempo": 180,
        "steps_per_beat": 2,
        "phrases": [phrase(1, cells)],
    }
    spare = guitarist("Partner")
    roster = {"name": "Duo", "players": [guitarist("Guitar"), spare]}
    assert {r["player"] for r in arrange(source, roster)} == {"Guitar", "Partner"}
    spare.update(restriction)
    (solo,) = arrange(source, roster)
    assert solo["player"] == "Guitar" and solo["cells"] == cells
