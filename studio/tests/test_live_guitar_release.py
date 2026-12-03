from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pytest

from acoustic.features import RATE, Audio
from acoustic.note_model import BasicPitch, NoteSpan
from acoustic.note_release import guitar_release_input, match_release_candidates


def waveforms() -> tuple[Audio, Audio]:
    t = np.arange(RATE) / RATE
    clean = 0.2 * np.sin(2 * np.pi * 440 * t)
    noisy = clean + np.random.default_rng(7).normal(0.0, 0.03, len(t))
    return clean, noisy


def test_noise_gate_does_not_mutate_samples_or_change_clock() -> None:
    clean, noisy = waveforms()
    original = noisy.copy()
    assert guitar_release_input(clean) is None
    assert guitar_release_input(np.zeros(RATE)) is None
    assert guitar_release_input(np.zeros(100)) is None
    filtered = guitar_release_input(noisy)
    assert filtered is not None and len(filtered) == len(noisy)
    assert np.isfinite(filtered).all()
    assert not np.array_equal(filtered, noisy)
    assert np.array_equal(noisy, original)


def test_release_matching_never_moves_or_adds_an_admitted_attack() -> None:
    base = [
        NoteSpan(60, 0.2, 0.7, 0.8),
        NoteSpan(64, 0.3, 0.6, 0.9),
        NoteSpan(60, 0.8, 1.1, 0.7),
    ]
    alternate = [
        NoteSpan(60, 0.22, 0.95, 0.6),
        NoteSpan(64, 0.6, 0.8, 0.7),
        NoteSpan(60, 0.79, 1.0, 0.9),
        NoteSpan(65, 0.6, 0.8, 0.7),
    ]
    result = match_release_candidates(base, alternate, 1.0, 1.5)
    assert [(n.pitch, n.start, n.score) for n in result] == [
        (n.pitch, n.start, n.score) for n in base
    ]
    assert [n.end for n in result] == pytest.approx([0.8, 0.6, 1.0])


def test_basic_pitch_guitar_release_uses_second_inference_only_on_noisy_input() -> None:
    clean, noisy = waveforms()
    model = object.__new__(BasicPitch)
    activity = np.zeros((80, 88))
    attacks = np.zeros_like(activity)
    activity[10:20, 39] = 0.8
    attacks[10, 39] = 0.8
    alternate = np.zeros_like(activity)
    alt_attacks = np.zeros_like(activity)
    alternate[10:40, 39] = 0.3
    alt_attacks[10, 39] = 0.8
    alternate[25:45, 40] = 0.8
    alt_attacks[25, 40] = 0.8
    original = (activity, attacks, 256.0)
    second = (alternate, alt_attacks, 256.0)
    infer = Mock(return_value=original)
    model._activations = infer  # type: ignore[method-assign]
    baseline = model.predict(clean, family="guitar")
    assert infer.call_count == 1
    infer.reset_mock()
    infer.side_effect = [original, second]
    improved = model.predict(noisy, family="guitar")
    assert infer.call_count == 2
    assert len(improved) == len(baseline) == 1
    assert (improved[0].pitch, improved[0].start, improved[0].score) == (
        baseline[0].pitch,
        baseline[0].start,
        baseline[0].score,
    )
    assert improved[0].end > baseline[0].end
    infer.reset_mock()
    infer.side_effect = None
    assert model.predict(noisy, family="keys")
    assert infer.call_count == 1
