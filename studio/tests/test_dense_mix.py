from pathlib import Path

import numpy as np
import pytest

from arrangement.allocation import arrange, parts
from arrangement.domain import Record
from arrangement.score.clock import ScoreClock
from arrangement.score.notation import score_xml
from arrangement.score.playback import midi
from arrangement.score.tablature import tab_xml
from research.dense_mix import metric, mix_sources, separation_metrics, stages, xml_notes
from research.live_separation_conditions import rms


def test_known_additive_contributions_and_equal_crowd_level() -> None:
    rng = np.random.default_rng(12)
    components = {
        "guitar": rng.normal(0, 0.04, (44100, 2)),
        "keys": rng.normal(0, 0.08, (44100, 2)),
    }
    crowd = rng.normal(0, 0.1, (44100, 2))
    for condition in ("studio", "live-real", "live-synthetic"):
        refs, mix, noise = mix_sources(components, condition, crowd)
        signal = np.sum(list(refs.values()), axis=0)
        np.testing.assert_allclose(mix, signal + noise, atol=1e-12)
        assert np.max(np.abs(mix)) <= 0.9 + 1e-12
        if condition == "studio":
            assert rms(noise) == 0
        else:
            assert 20 * np.log10(rms(signal) / rms(noise)) == pytest.approx(12)
    assert not np.array_equal(
        mix_sources(components, "studio")[1], mix_sources(components, "live-real", crowd)[1]
    )


def test_exact_string_fret_offset_and_duplicate_matching() -> None:
    reference = [
        {"pitch": 60, "start": 0.1, "end": 0.2, "string": 2, "fret": 1},
        {"pitch": 60, "start": 0.17, "end": 0.3, "string": 2, "fret": 1},
    ]
    predicted = [
        {"pitch": 60, "start": 0.14, "end": 0.21, "string": 3, "fret": 5},
        {"pitch": 60, "start": 0.09, "end": 0.28, "string": 2, "fret": 1},
        {"pitch": 72, "start": 0.17, "end": 0.3, "string": 1, "fret": 8},
    ]
    assert metric(reference, predicted)["matches"] == 2
    assert metric(reference, predicted, offset=True)["matches"] == 1
    assert metric(reference, predicted, fingering=True)["matches"] == 1


def test_xml_pickup_chord_staff_backup_and_tie(tmp_path: Path) -> None:
    # First measure has a non-quarter pickup with two unequal cells (0.06, 0.12).
    # At 100 BPM and divisions=100 these are 10 and 20 ticks, not 25 each.
    xml = tmp_path / "score.musicxml"
    xml.write_text(
        "<score-partwise><part id='P2'><measure number='1'>"
        "<attributes><divisions>100</divisions></attributes>"
        "<note><rest/><duration>10</duration></note>"
        "<note><pitch><step>C</step><octave>4</octave></pitch><duration>20</duration>"
        "<notations><technical><string>2</string><fret>1</fret></technical></notations></note>"
        "<note><chord/><pitch><step>E</step><octave>4</octave></pitch><duration>20</duration></note>"
        "<backup><duration>30</duration></backup>"
        "<note><pitch><step>E</step><octave>3</octave></pitch><duration>30</duration>"
        "<tie type='stop'/></note></measure></part></score-partwise>"
    )
    clock = ScoreClock(4, 4, ((0.06, 0.12),))
    assert xml_notes(xml, clock, 100) == [
        ("P2", 1, {"pitch": 60, "start": 0.06, "string": 2, "fret": 1}),
        ("P2", 1, {"pitch": 64, "start": 0.06}),
    ]


def test_separation_metrics_distinguish_level_error_from_shape() -> None:
    ref = np.array([[1.0, -1.0], [-1.0, 1.0], [0.0, 0.0]])
    result = separation_metrics(ref, ref * 0.5)
    assert result["sdr"] == pytest.approx(20 * np.log10(2))
    silent = separation_metrics(ref, np.zeros_like(ref))
    assert silent["sdr"] == 0
    assert silent["si_sdr"] is None


@pytest.mark.parametrize("instrument", ["guitar", "keys"])
def test_written_native_guitar_separate_from_keyboard_reassignment(
    tmp_path: Path, instrument: str
) -> None:
    source: Record = {
        "title": "Attribution",
        "tempo": 120,
        "steps_per_beat": 1,
        "phrases": [
            {
                "id": "guitar-1",
                "bar": 1,
                "instrument": "guitar",
                "role": "pulse",
                "level": 2,
                "required": True,
                "cells": [[40], [45], [], []],
                "continuations": [[], [], [], []],
            }
        ],
        "tracks": [
            {
                "name": "guitar",
                "model_notes": [
                    {"pitch": 40, "start": 0.0, "end": 0.45, "score": 1.0},
                    {"pitch": 45, "start": 0.5, "end": 0.95, "score": 1.0},
                ],
                "events": [],
            }
        ],
        "timeline": [{"bar": 1, "start": 0.0, "end": 2.0, "cell_starts": [0, 0.5, 1, 1.5]}],
    }
    profile: Record = {
        "name": "Test player",
        "players": [
            {
                "id": "Player",
                "instrument": instrument,
                "roles": ["pulse"],
                "range": [40, 85],
                "polyphony": 5,
                "level": 3,
                "simplify": True,
            }
        ],
    }
    decisions = arrange(source, profile)
    tracks = list(parts(source, profile, decisions))
    score = score_xml(source["title"], source["tempo"], tracks, decisions, source)
    (tmp_path / "score.musicxml").write_bytes(score)
    (tmp_path / "guide.mid").write_bytes(midi(source["tempo"], tracks, decisions, source))
    part_dir = tmp_path / "parts"
    part_dir.mkdir()
    if instrument == "guitar":
        (part_dir / "P1.tab.musicxml").write_bytes(tab_xml(score, "guitar"))
    ledger = stages({"source": source, "profile": profile, "decisions": decisions}, tmp_path)
    guitar = ledger["guitar"]
    assert len(guitar["score"]) == len(guitar["guide"]) == 2
    assert len(guitar.get("native_score", [])) == (2 if instrument == "guitar" else 0)
    assert len(guitar.get("tab", [])) == (2 if instrument == "guitar" else 0)
