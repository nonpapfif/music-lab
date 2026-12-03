"""Synthetic key evidence and rotation invariance checks."""

import numpy as np
import pytest

from acoustic.clock_features import RATE, Audio
from acoustic.key_estimation import (
    KeyEvidence,
    collect_evidence,
    key_frames,
    key_scores,
    likely_key,
    rotated_features,
)


def progression(chords: list[tuple[int, ...]], *, semitones: float = 0.0) -> Audio:
    time = np.arange(RATE, dtype=float) / RATE
    return np.concatenate(
        [
            0.09
            * sum(
                (
                    np.sin(2 * np.pi * 440 * 2 ** ((pitch + semitones - 69) / 12) * time)
                    for pitch in chord
                ),
                start=np.zeros(RATE),
            )
            for chord in chords
        ]
    )


MAJOR_C = [
    (48, 60, 64, 67),
    (48, 60, 64, 67),
    (41, 53, 57, 60),
    (43, 55, 59, 62),
    (48, 60, 64, 67),
    (48, 60, 64, 67),
    (50, 62, 65, 69),
    (43, 55, 59, 62),
    (48, 60, 64, 67),
]


@pytest.mark.parametrize("offset", [0.0, 0.23, -0.21])
def test_tuning_aware_chroma_preserves_tonic(offset: float) -> None:
    evidence = collect_evidence(key_frames(progression(MAJOR_C, semitones=offset)))
    assert likely_key(key_scores(evidence, "krumhansl", 0.4, 0.2), evidence) == "C major"
    assert np.argmax(evidence.bass) == 0


@pytest.mark.parametrize("noise", [False, True])
def test_no_tonal_candidate_for_unpitched_audio(noise: bool) -> None:
    x = np.random.default_rng(31).normal(0, 0.08, RATE * 8) if noise else np.zeros(RATE * 8)
    evidence = collect_evidence(key_frames(x))
    assert likely_key(key_scores(evidence), evidence, margin=0.0) is None


def test_ranker_features_are_transposition_equivariant() -> None:
    rng = np.random.default_rng(22)
    e = KeyEvidence(rng.random(12), rng.random(12), rng.random(24), np.zeros(12), 0.5, 10.0)
    shift = 5
    shifted = KeyEvidence(
        np.roll(e.chroma, shift),
        np.roll(e.bass, shift),
        np.roll(e.chords.reshape(2, 12), shift, axis=1).ravel(),
        e.notes,
        e.strength,
        e.duration,
    )
    a = rotated_features(e).reshape(2, 12, 98)
    b = rotated_features(shifted).reshape(2, 12, 98)
    np.testing.assert_allclose(b, np.roll(a, shift, axis=1))


def test_regions_use_source_time_not_whole_song_histogram() -> None:
    x = np.concatenate([progression(MAJOR_C), progression(MAJOR_C, semitones=6.0)])
    frames = key_frames(x)
    first = collect_evidence(frames, start=0.0, end=9.0)
    second = collect_evidence(frames, start=9.0, end=18.0)
    assert likely_key(key_scores(first, "krumhansl", 0.4, 0.2), first) == "C major"
    assert likely_key(key_scores(second, "krumhansl", 0.4, 0.2), second) == "F# major"
