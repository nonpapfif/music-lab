import json
from itertools import combinations
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import soundfile as sf

from acoustic.analyzer import AudioAnalyzer
from acoustic.difficulty import assess_difficulty
from acoustic.features import RATE, Audio
from acoustic.note_model import NoteSpan
from acoustic.source_midi import SourceMidiWriter
from acoustic.transcription import GridTranscriber
from arrangement.allocation import arrange
from arrangement.domain import Record
from arrangement.engine import render_arrangement
from arrangement.playability import hand_split, max_keyboard_notes
from arrangement.score.playback import tone
from research.score_loss import xml_attack_counts
from research.score_loss_ground_truth import fidelity, read_midi
from research.score_loss_keyboard import measure

ROOT = Path(__file__).resolve().parents[1]


def keyboard_profile(instrument: str, level: int = 3, polyphony: int = 6) -> Record:
    player = {
        "id": "Keyboard",
        "instrument": instrument,
        "roles": ["harmony", "hook", "melody"],
        "level": level,
        "range": [36, 84],
        "polyphony": polyphony,
        "simplify": True,
    }
    return {"name": "Keyboard test", "players": [player]}


def measured_source(
    instrument: str,
    cells: list[list[int]],
    held: list[list[int]],
    steps: int = 4,
    *,
    tempo: int = 100,
    role: str = "harmony",
) -> Record:
    length = 60 / tempo / steps
    starts = [i * length for i in range(len(cells))]
    duration = len(cells) * length
    level, evidence = assess_difficulty(cells, held, starts, duration, starts[::steps], role)
    return {
        "title": "Keyboard fixture",
        "tempo": tempo,
        "steps_per_beat": steps,
        "beats_per_bar": len(cells) // steps,
        "timeline": [{"bar": 1, "start": 0, "end": duration, "cell_starts": starts}],
        "phrases": [
            {
                "id": "keyboard",
                "bar": 1,
                "instrument": instrument,
                "role": role,
                "level": level,
                "required": True,
                "cells": cells,
                "continuations": held,
                "difficulty_evidence": evidence,
            }
        ],
    }


@pytest.mark.parametrize("instrument", ["keys", "synth"])
def test_written_keyboard_notes_preserve_playable_chords_and_duration(
    instrument: str, tmp_path: Path
) -> None:
    # Eight ordinary eighth-note major-seventh chords, or a staggered sustained pad.
    if instrument == "keys":
        notes = [NoteSpan(p, i * 0.3, (i + 1) * 0.3, 1) for i in range(8) for p in (60, 64, 67, 71)]
    else:
        notes = [NoteSpan(p, 0.0, 2.4, 1) for p in (60, 64, 67)] + [NoteSpan(71, 0.3, 2.4, 1)]
    midi_path, audio_path = tmp_path / "written.mid", tmp_path / "written.flac"
    SourceMidiWriter().write_spans(midi_path, instrument, 100, notes, 2.4, "written_fixture")
    ref = read_midi(midi_path)
    audio = np.zeros(round(RATE * 2.4))
    for n in ref:
        start, end = round(n.start * RATE), round(n.end * RATE)
        audio[start:end] += tone(n.pitch, end - start, instrument)
    sf.write(audio_path, audio * (0.8 / float(np.max(np.abs(audio)))), RATE)

    class WrittenModel:
        def predict(self, x: Audio) -> list[NoteSpan]:
            return ref

    source = AudioAnalyzer(transcriber=GridTranscriber(WrittenModel())).analyze(
        audio_path,
        tmp_path / "analysis",
        stems={instrument: audio_path},
        bpm=100,
        first_downbeat=0,
        steps_per_beat=4,
    )
    assert source["phrases"][0]["level"] > 3
    profile = keyboard_profile(instrument)
    out = tmp_path / "score"
    report = render_arrangement(source, profile, out)
    actual = read_midi(out / "guide.mid")
    result = fidelity(ref, actual)
    assert result["pitch_onset"]["f1"] == 1.0
    assert result["pitch_onset_offset"]["f1"] == 1.0
    assert xml_attack_counts(out / "score.musicxml")["Keyboard"] == len(ref)
    assert all(r["status"] == "assigned" for r in report["decisions"])
    trace = measure(source, profile, ref)
    assert trace["stages"]["sounding"]["ground_truth"]["pitch_onset_offset"]["f1"] == 1.0
    assert trace["folded_source_attacks"] == 0


def test_keyboard_chord_reduction_preserves_distinct_color_and_register() -> None:
    cells = [[48, 60, 64, 67, 71]] * 16
    holds = [[], *cells[1:]]
    source = measured_source("keys", cells, holds)
    row = arrange(source, keyboard_profile("keys", polyphony=3))[0]
    assert row["cells"] == [[48, 64, 71]] * 16
    assert row["continuations"] == [[], *row["cells"][1:]]
    assert "chord reduced" in row["changes"]
    assert all(
        len(hand) <= 3 and (not hand or max(hand) - min(hand) <= 12)
        for shape in row["technique"]
        for hand in shape["hands"]
    )
    # An exact in-range source pitch wins over a folded duplicate when reducing a chord.
    source = measured_source("synth", [[34, 58, 62, 65]] * 16, [[], *[[34, 58, 62, 65]] * 15])
    reduced = arrange(source, keyboard_profile("synth", polyphony=3))[0]
    assert reduced["cells"][0] == [58, 62, 65]
    assert "octave displacement" in reduced["changes"]


@pytest.mark.parametrize("profile_name", ["band-live", "six-piece"])
@pytest.mark.parametrize(
    "role,chord,hands",
    [
        ("hook", [48, 52, 64, 79, 83], [[48, 52], [79, 83]]),
        ("harmony", [48, 52, 59, 64, 79], [[48, 52, 59], [79]]),
    ],
)
def test_open_major_seventh_uses_the_playable_octave_duplicate(
    profile_name: str, role: str, chord: list[int], hands: list[list[int]], tmp_path: Path
) -> None:
    cells = [chord] * 16
    source = measured_source("keys", cells, [[], *cells[1:]], tempo=120, role=role)
    profile = json.loads((ROOT / "profiles" / f"{profile_name}.json").read_text())
    report = render_arrangement(source, profile, tmp_path)
    row = report["decisions"][0]
    notes = sorted(n for hand in hands for n in hand)
    assert row["instrument"] == "keys"
    assert row["cells"] == [notes] * 16
    assert row["continuations"] == [[], *[notes] * 15]
    assert all(shape["hands"] == hands for shape in row["technique"])
    actual = sorted(read_midi(tmp_path / "guide.mid"), key=lambda n: n.pitch)
    assert [n.pitch for n in actual] == notes
    assert [n.start for n in actual] == pytest.approx([0.0] * 4)
    assert [n.end for n in actual] == pytest.approx([2.0] * 4)
    score = ET.parse(tmp_path / "score.musicxml")
    assert xml_attack_counts(tmp_path / "score.musicxml")[row["player"]] == 4
    part = next(
        p.attrib["id"]
        for p in score.findall("./part-list/score-part")
        if p.findtext("part-name") == row["player"]
    )
    lengths: dict[int, float] = {}
    for bar_xml in score.findall(f"./part[@id='{part}']/measure"):
        divisions = int(bar_xml.findtext("attributes/divisions", "1"))
        for note in bar_xml.findall("note"):
            pitch = note.find("pitch")
            if pitch is None:
                continue
            number = (
                (int(pitch.findtext("octave", "0")) + 1) * 12
                + {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[
                    pitch.findtext("step", "")
                ]
                + int(pitch.findtext("alter", "0"))
            )
            lengths[number] = (
                lengths.get(number, 0) + int(note.findtext("duration", "0")) / divisions
            )
    assert lengths == {n: 4.0 for n in notes}


@pytest.mark.parametrize("level", [1, 3])
def test_keyboard_capacity_agrees_with_exhaustive_two_hand_placement(level: int) -> None:
    for chord in ([36, 48, 52, 59, 64, 79, 83], list(range(55, 67)), [40, 60, 80, 100]):
        expected = max(
            size
            for size in range(len(chord) + 1)
            if any(
                hand_split(list(notes), level) is not None for notes in combinations(chord, size)
            )
        )
        assert max_keyboard_notes(chord, level) == expected


def test_keyboard_trace_checks_the_selected_alternate_range() -> None:
    cells = [[60]] * 16
    source = measured_source("keys", cells, [[], *cells[1:]], tempo=120)
    ref = [NoteSpan(60, 0, 2.0, 1)]
    source["tracks"] = [
        {
            "model_notes": [{"pitch": 60, "start": 0.0, "end": 2.0, "score": 1}],
            "events": [
                {"pitches": [60], "start": 0.0, "end": 2.0, "continued": [], "confidence": 1}
            ],
        }
    ]
    profile = keyboard_profile("keys")
    profile["players"][0].update(
        range=[24, 35],
        roles=["bass"],
        alternates=[{"instrument": "keys", "range": [36, 96], "roles": ["harmony"]}],
    )
    trace = measure(source, profile, ref)
    assert trace["stages"]["sounding"]["ground_truth"]["pitch_onset_offset"]["f1"] == 1.0


def test_keyboard_reduction_still_applies_to_fast_beginner_and_edited_phrases() -> None:
    chord = [60, 64, 67, 71]
    cells = [chord] * 16
    source = measured_source("keys", cells, [[] for _ in cells])
    fast = source["phrases"][0]
    # 16 attacks / 2.4 s fits level 3; explicitly raise evidence above the existing 7/s bound.
    fast["difficulty_evidence"]["attacks_per_second"] = 8.0
    row = arrange(source, keyboard_profile("keys"))[0]
    assert sum(bool(c) for c in row["cells"]) == 4
    assert max(map(len, row["cells"])) == 2
    fast["difficulty_evidence"]["attacks_per_second"] = 6.7
    for level in (1, 2):
        assert max(map(len, arrange(source, keyboard_profile("keys", level))[0]["cells"])) == 2
    fast["musician_edited_steps"] = [1]
    assert max(map(len, arrange(source, keyboard_profile("keys"))[0]["cells"])) == 2


def test_native_keyboard_does_not_consume_bass_or_reserved_layer_capacity() -> None:
    # Core keyboard, bass and a separate non-band source retain distinct attribution.
    source = measured_source("keys", [[60, 64, 67, 71]] * 16, [[], *[[60, 64, 67, 71]] * 15])
    own = source["phrases"][0]
    source["phrases"].extend(
        [
            {
                **own,
                "id": "bass",
                "instrument": "bass",
                "role": "bass",
                "level": 1,
                "cells": [[36]] * 16,
                "continuations": [[], *[[36]] * 15],
            },
            {
                **own,
                "id": "strings",
                "instrument": "strings",
                "level": 1,
                "cells": [[72]] * 16,
                "continuations": [[], *[[72]] * 15],
            },
        ]
    )
    roster = json.loads((ROOT / "profiles/band-live.json").read_text())
    rows = {r["phrase"]: r for r in arrange(source, roster)}
    assert rows["bass"]["instrument"] == "bass"
    assert rows["keyboard"]["instrument"] == "keys"
    assert rows["keyboard"]["cells"] == own["cells"]
    assert rows["strings"]["status"] == "assigned"
    assert rows["strings"]["source_instrument"] == "strings"


@pytest.mark.parametrize("label", ["synth lead", "synth pad"])
def test_named_synth_preserves_identity_as_core_source(label: str) -> None:
    cells = [[60, 64, 67, 71]] * 16
    source = measured_source(label, cells, [[], *cells[1:]])
    roster = keyboard_profile("synth")
    row = arrange(source, roster)[0]
    assert row["source_instrument"] == label and row["cells"] == cells
    roster["cover_non_band"] = True
    covered = arrange(source, roster)[0]
    assert covered["cells"] == cells
    assert covered["source_instrument"] == label
    assert "cover_role" not in covered and "cover_sound" not in covered
