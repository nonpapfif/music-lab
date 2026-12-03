"""Attack-clock gate suppresses imprecisely written palm-mute cues."""

import numpy as np

from acoustic.features import RATE
from acoustic.guitar_pm_clock import attack_anchors, clock_pass
from acoustic.guitar_techniques import METHOD, project
from acoustic.note_model import NoteSpan


def test_attack_clock_is_independent_of_score_grid() -> None:
    t = np.arange(RATE) / RATE
    x = 0.5 * np.exp(-30 * np.maximum(0, t - 0.5)) * (t >= 0.5) * np.sin(2 * np.pi * 440 * t)
    anchor = attack_anchors(x, NoteSpan(69, 0.49, 0.65, 0.9))["attack35"]
    assert abs(anchor - 0.5) < 0.006
    assert clock_pass(0.49, 0.5, anchor)
    assert not clock_pass(0.56, 0.5, anchor)
    assert not clock_pass(0.49, 0.55, anchor)


def test_palm_projection_abstains_when_clock_misaligned() -> None:
    phrase = {"bar": 1, "cells": [[], [69], [], []], "continuations": [[], [], [], []]}
    timeline = [{"bar": 1, "cell_starts": [0, 0.125, 0.25, 0.375], "end": 0.5}]
    note = NoteSpan(69, 0.13, 0.24, 0.9)
    mark = {
        "pitch": 69,
        "start": 0.13,
        "end": 0.24,
        "kind": "palm_mute",
        "score": 1.0,
        "method": METHOD,
    }
    project([phrase], timeline, [note], [{**mark, "attack_anchor": 0.18}])
    assert "guitar_technique_evidence" not in phrase
    project([phrase], timeline, [note], [{**mark, "attack_anchor": 0.127}])
    assert phrase["guitar_technique_evidence"] == [{"step": 1, **mark, "attack_anchor": 0.127}]
