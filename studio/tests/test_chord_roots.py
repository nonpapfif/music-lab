from typing import Any

import numpy as np
import pytest
from scipy.special import logsumexp

from acoustic.chord_estimation import viterbi
from acoustic.chord_roots import (
    BLOCKS,
    FEATURES,
    context_mean,
    note_features,
    root_features,
    root_log_probs,
)
from acoustic.features import Audio

Record = dict[str, Any]


def note(pitch: int, start: float, end: float, score: float = 1.0) -> Record:
    return {"pitch": pitch, "start": start, "end": end, "score": score}


def random_blocks(rng: np.random.Generator, cells: int) -> dict[str, Audio]:
    return {name: rng.random((cells, 12)) for name in BLOCKS}


def test_note_features_weight_overlap_by_score() -> None:
    boundaries = np.array([0.0, 1.0, 2.0, 3.0])
    tracks = [{"name": "guitar", "model_notes": [note(60, 0.5, 2.0, 0.5), note(64, 0.0, 3.0)]}]
    chroma, _ = note_features(tracks, boundaries)
    expected = np.zeros((3, 12))
    expected[0, [0, 4]] = [0.25, 1.0]
    expected[1, [0, 4]] = [0.5, 1.0]
    expected[2, 4] = 1.0
    expected /= expected.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(chroma, expected)


def test_bass_track_supplies_low_register() -> None:
    boundaries = np.array([0.0, 1.0, 2.0])
    guitar = {"name": "guitar", "model_notes": [note(40, 0.0, 2.0)]}
    low = {"name": "bass", "model_notes": [note(45, 0.0, 1.0), note(52, 0.0, 1.0)]}
    _, bass = note_features([guitar, low], boundaries)
    expected = np.zeros(12)
    expected[9] = 1.0
    expected[4] = np.exp(-7 / 4)
    np.testing.assert_allclose(bass[0], expected / expected.sum())
    # The bass stem rests in the second cell, so the guitar does not fill in.
    np.testing.assert_allclose(bass[1], np.zeros(12))


def test_lowest_admitted_note_drives_bass_without_bass_track() -> None:
    boundaries = np.array([0.0, 1.0])
    guitar = {"name": "guitar", "model_notes": [note(40, 0.0, 1.0)]}
    keys = {"name": "keys", "model_notes": [note(45, 0.0, 1.0), note(52, 0.0, 1.0)]}
    _, bass = note_features([guitar, keys], boundaries)
    expected = np.zeros(12)
    expected[4] = 1.0 + np.exp(-12 / 4)
    expected[9] = np.exp(-5 / 4)
    np.testing.assert_allclose(bass[0], expected / expected.sum())


def test_non_harmonic_families_are_ignored() -> None:
    boundaries = np.array([0.0, 1.0])
    tracks = [
        {"name": "drums", "model_notes": [note(36, 0.0, 1.0)]},
        {"name": "vocals", "model_notes": [note(69, 0.0, 1.0)]},
        {"name": "piano", "model_notes": [note(60, 0.0, 1.0)]},
    ]
    chroma, bass = note_features(tracks, boundaries)
    expected = np.zeros((1, 12))
    expected[0, 0] = 1.0
    np.testing.assert_allclose(chroma, expected)
    np.testing.assert_allclose(bass, expected)


@pytest.mark.parametrize("model_notes", [None, []])
def test_events_are_the_fallback(model_notes: list[Record] | None) -> None:
    boundaries = np.array([0.0, 1.0])
    events = [
        {"start": 0.0, "end": 1.0, "pitches": [60, 64], "continued": [64, 67], "confidence": 0.5},
        {"start": 0.0, "end": 1.0, "pitches": [62]},
    ]
    track: Record = {"name": "keys", "events": events}
    if model_notes is not None:
        track["model_notes"] = model_notes
    chroma, _ = note_features([track], boundaries)
    expected = np.zeros(12)
    expected[[0, 4, 7]] = 0.5
    expected[2] = 1.0
    np.testing.assert_allclose(chroma[0], expected / expected.sum())


def test_empty_tracks_give_zero_rows() -> None:
    chroma, bass = note_features([], np.linspace(0.0, 4.0, 5))
    assert chroma.shape == bass.shape == (4, 12)
    assert not chroma.any() and not bass.any()


@pytest.mark.parametrize("half", [0, 1, 3])
def test_context_mean_matches_brute_force(half: int) -> None:
    rows = np.random.default_rng(half).random((7, 12))
    expected = np.array(
        [rows[max(0, i - half) : min(len(rows), i + half + 1)].mean(axis=0) for i in range(7)]
    )
    np.testing.assert_allclose(context_mean(rows, half), expected)


def test_root_features_are_tied_across_transpositions() -> None:
    rng = np.random.default_rng(0)
    blocks = random_blocks(rng, 20)
    features = root_features(blocks, 2)
    assert features.shape == (20, 12, FEATURES)
    for root in (1, 5, 11):
        rolled = {name: np.roll(rows, -root, axis=1) for name, rows in blocks.items()}
        np.testing.assert_allclose(features[:, root], root_features(rolled, 2)[:, 0])


def test_root_log_probs_are_normalized_and_equivariant() -> None:
    rng = np.random.default_rng(1)
    blocks = random_blocks(rng, 16)
    uniform = root_log_probs(blocks, 2, np.zeros(FEATURES))
    np.testing.assert_allclose(uniform, np.full((16, 12), -np.log(12)))
    weights = rng.normal(size=FEATURES)
    log_probs = root_log_probs(blocks, 2, weights)
    np.testing.assert_allclose(logsumexp(log_probs, axis=1), np.zeros(16), atol=1e-12)
    for shift in (2, 7):
        moved = {name: np.roll(rows, shift, axis=1) for name, rows in blocks.items()}
        np.testing.assert_allclose(
            root_log_probs(moved, 2, weights), np.roll(log_probs, shift, axis=1)
        )


def test_viterbi_constant_array_matches_float() -> None:
    scores = np.random.default_rng(2).normal(size=(40, 6))
    for cost in (0.0, 0.5, 2.0):
        np.testing.assert_array_equal(
            viterbi(scores, cost), viterbi(scores, np.full(len(scores), cost))
        )


def test_viterbi_per_cell_cost_places_the_change() -> None:
    scores = np.zeros((6, 2))
    scores[0, 0] = 100.0
    scores[1:, 1] = 10.0
    np.testing.assert_array_equal(viterbi(scores, 0.0), [0, 1, 1, 1, 1, 1])
    costs = np.full(6, 1e6)
    costs[3] = 0.0
    np.testing.assert_array_equal(viterbi(scores, costs), [0, 0, 0, 1, 1, 1])
