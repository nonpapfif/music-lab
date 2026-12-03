from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np
import pytest

from research.transcription_gt import basic, metrics


def note(start: float, end: float, pitch: int, **kwargs: Any) -> dict[str, Any]:
    return {"start": start, "end": end, "pitch": pitch, **kwargs}


@pytest.mark.skipif(importlib.util.find_spec("mir_eval") is None, reason="research dependency")
def test_pitch_and_offset_metric_and_disjoint_errors() -> None:
    ref = [
        note(0, 0.1, 40),
        note(1, 1.1, 42),
        note(2, 2.1, 44),
        note(3, 3.1, 46),
        note(4, 4.1, 48),
    ]
    est = [
        note(0.05, 0.15, 40),
        note(1, 1.5, 42),
        note(2, 2.1, 56),
        note(3, 3.1, 47),
        note(5, 5.1, 48),
    ]
    score = metrics.score(ref, est)
    assert score["onset_matches"] == 2
    assert score["offset_matches"] == 1
    assert score["onset"]["f1"] == 0.4
    assert score["octave_errors"] == 1
    assert score["pitch_class_errors"] == 1
    assert score["misses_after_pitch_errors"] == 1
    assert score["extras_after_pitch_errors"] == 1


@pytest.mark.skipif(importlib.util.find_spec("mir_eval") is None, reason="research dependency")
def test_same_pitch_on_different_strings_and_one_to_one() -> None:
    ref = [note(0, 0.1, 64, string=1, fret=0)]
    est = [note(0, 0.1, 64, string=2, fret=5), note(0, 0.1, 64, string=2, fret=5)]
    score = metrics.score(ref, est)
    assert score["onset_matches"] == 1
    assert score["tab_matches"] == 0
    assert score["extras_after_pitch_errors"] == 1


def test_basic_decoder_thresholds_and_minimum() -> None:
    activity = np.zeros((20, 2))
    attacks = activity.copy()
    activity[0:6, 0] = 0.7
    activity[8:17, 1] = 0.26
    attacks[8, 1] = 0.8
    assert not basic.decode_frames(activity, attacks, 6000, basic.DEFAULT)
    spans = basic.decode_frames(activity, attacks, 6000, basic.Settings(0.2, 0.52, 4))
    assert [s.pitch for s in spans] == [21, 22]
    assert len({s.name for s in basic.grid()}) == 36
