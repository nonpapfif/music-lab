from __future__ import annotations

import numpy as np

from acoustic.features import RATE
from acoustic.general_synth_pitch import (
    SHIFTS,
    VARIANTS,
    Hypotheses,
    decode,
    guard_accepts,
    hypotheses,
)
from acoustic.note_model import NoteSpan
from research.general_synth_pitch import labels


def test_hypotheses_have_independent_timing_and_register_options() -> None:
    t = np.arange(RATE) / RATE
    x = np.sin(2 * np.pi * 440 * t) * np.clip((t - 0.1) / 0.1, 0, 1)
    notes = [NoteSpan(69, 0.2, 0.8, 0.8)]
    activity = np.zeros((100, 88))
    attacks = np.zeros_like(activity)
    activity[15:80, 48] = 0.8
    attacks[15, 48] = 0.9
    batch = hypotheses(x, notes, activity, attacks, 0.01)
    assert batch.features.shape[:2] == (1, len(SHIFTS) * VARIANTS)
    assert batch.starts[0, 0] == notes[0].start
    assert batch.starts[0, 2] == 0.15
    assert np.isfinite(batch.features).all()
    y = labels(batch, [NoteSpan(69, 0.12, 0.8, 1.0)])
    assert y[0, 2] == 1
    assert y[0, 0] == 0
    assert not y[0, VARIANTS:].any()


def test_combiner_deduplicates_and_preserves_release_clock() -> None:
    notes = [
        NoteSpan(60, 0.2, 0.9, 0.9),
        NoteSpan(72, 0.21, 0.6, 0.7),
        NoteSpan(60, 0.7, 1.0, 0.8),
        NoteSpan(21, 1.1, 1.6, 0.8),
    ]
    size = len(SHIFTS) * VARIANTS
    starts = np.repeat(np.array([n.start for n in notes])[:, None], size, axis=1)
    valid = np.ones((4, size), bool)
    valid[3, 2 * VARIANTS] = False
    batch = Hypotheses(notes, starts, np.zeros((4, size, 1)), valid)
    logits = np.full((4, size), -10.0)
    logits[0, 0] = 3
    logits[1, 2 * VARIANTS] = 2
    logits[2, 0] = 2
    logits[3, 0] = 1
    logits[3, 2 * VARIANTS] = 10
    result = decode(batch, logits, threshold=-2.5, shift_bias=0.5, onset_bias=0)
    assert [(n.pitch, n.start, n.end) for n in result] == [
        (60, 0.2, 0.7),
        (60, 0.7, 1.0),
        (21, 1.1, 1.6),
    ]
    assert notes[0].end == 0.9


def test_combiner_respects_margin_and_original_onset() -> None:
    note = NoteSpan(60, 0.2, 0.9, 0.9)
    size = len(SHIFTS) * VARIANTS
    starts = np.full((1, size), 0.2)
    starts[0, 1] = 0.10
    valid = np.ones((1, size), bool)
    batch = Hypotheses([note], starts, np.zeros((1, size, 1)), valid)
    logits = np.full((1, size), -10.0)
    logits[0, 0] = 2
    logits[0, 1] = 2.3
    logits[0, 3] = 2.5
    assert decode(batch, logits, threshold=0, shift_bias=1, onset_bias=0.5) == [note]
    candidate = decode(batch, logits, threshold=0, shift_bias=0, onset_bias=0)
    assert candidate[0].pitch == 72
    assert decode(batch, logits, threshold=3, shift_bias=0, onset_bias=0) == []


def test_strict_shift_needs_both_acoustic_and_neural_support() -> None:
    note = NoteSpan(60, 0.2, 0.9, 0.9)
    size = len(SHIFTS) * VARIANTS
    starts = np.full((1, size), 0.2)
    features = np.zeros((1, size, 66))
    features[:, :, 15:17] = 0.5
    features[:, :, 36] = 0.5
    batch = Hypotheses([note], starts, features, np.ones((1, size), bool))
    logits = np.full((1, size), -10.0)
    logits[0, 0] = 2
    shifted = VARIANTS
    logits[0, shifted] = 5
    kwargs = {"threshold": 0.0, "shift_bias": 2.5, "onset_bias": 0.0}
    assert decode(batch, logits, allowed="strict", **kwargs) == [note]
    features[0, shifted, 13:15] = 0.8
    assert decode(batch, logits, allowed="strict", **kwargs) == [note]
    features[0, shifted, 32] = 0.8
    assert decode(batch, logits, allowed="strict", **kwargs)[0].pitch == 72


def test_guard_abstains_from_weak_hypotheses_and_empty_candidate() -> None:
    notes = [NoteSpan(60, 0.2, 0.8, 0.9)]
    size = len(SHIFTS) * VARIANTS
    batch = Hypotheses(
        notes, np.full((1, size), 0.2), np.zeros((1, size, 66)), np.ones((1, size), bool)
    )
    logits = np.zeros((1, size))
    params = {"confidence": 1.5, "retention": 0.1, "duration": 1.0}
    assert not guard_accepts(batch, logits, notes, **params)
    logits[0, 0] = 2.0
    assert guard_accepts(batch, logits, notes, **params)
    assert not guard_accepts(batch, logits, [], **params)
