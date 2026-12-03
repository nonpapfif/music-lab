from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("mir_eval")

from acoustic.features import RATE
from acoustic.note_model import NoteSpan
from research.live_transcription import (
    DEFAULTS,
    METHODS,
    onset,
    preprocessing,
    select,
    settings_grid,
)
from research.live_transcription_data import clip_notes
from research.live_transcription_release import release_correction
from research.live_transcription_round1_alignment import align
from research.live_transcription_summary import paired


def test_proxy_reference_clock_and_crop() -> None:
    ref = [
        {"pitch": 60, "start": 0.5, "end": 2.0},
        {"pitch": 61, "start": 2.0, "end": 3.0},
        {"pitch": 62, "start": 3.0, "end": 5.0},
    ]
    assert clip_notes(ref, 2.0, 1.0) == [
        {"pitch": 60, "start": 0.0, "end": 1.0},
        {"pitch": 61, "start": 1.0, "end": 2.0},
    ]


def test_onset_one_to_one_and_left_edge_exclusion() -> None:
    ref = [
        {"pitch": 60, "start": 0.0, "end": 0.2},
        {"pitch": 64, "start": 0.5, "end": 1.0},
    ]
    spans = [
        NoteSpan(60, 0.0, 0.2, 1.0),
        NoteSpan(64, 0.51, 1.0, 1.0),
        NoteSpan(64, 0.53, 1.0, 1.0),
    ]
    assert onset(ref, spans, 2.0) == pytest.approx(2 / 3)


def test_noise_filter_preserves_clock_and_detects_broadband_noise() -> None:
    t = np.arange(2 * RATE) / RATE
    clean = 0.2 * np.sin(2 * np.pi * 440 * t)
    noisy = clean + np.random.default_rng(8).normal(0.0, 0.03, len(t))
    waves, clean_features = preprocessing(clean)
    noisy_waves, noise_features = preprocessing(noisy)
    assert np.array_equal(waves["raw"], clean)
    assert noise_features["broadband"] > clean_features["broadband"]
    assert noise_features["floor"] > clean_features["floor"]
    assert set(waves) == set(METHODS)
    assert all(len(x) == len(clean) and np.isfinite(x).all() for x in noisy_waves.values())


def test_selector_prefers_gain_only_above_clean_cutoff() -> None:
    rows = []
    for family, baseline in DEFAULTS.items():
        selected = next(s for s in settings_grid(family) if s != baseline)
        for condition, feature in (("clean", 0.1), ("live", 0.5)):
            values = {
                name: {setting.name: 0.5 for setting in settings_grid(family)} for name in METHODS
            }
            values["floor"][selected.name] = 0.2 if condition == "clean" else 0.8
            rows.append(
                {
                    "target": family,
                    "condition": condition,
                    "features": {"broadband": feature, "floor": feature},
                    "scores": values,
                }
            )
    for family, result in select(rows).items():
        best = result["selected"]
        assert best["method"] == "floor"
        assert best["gain"] == pytest.approx(0.3)
        assert best["cutoff"] > 0.1
        assert best["settings"] != DEFAULTS[family].__dict__


def test_paired_bootstrap_keeps_song_groups() -> None:
    values = [("a", 0.2, 0.4), ("a", 0.4, 0.6), ("b", 0.5, 0.7)]
    result = paired(values)
    assert result["groups"] == 2
    assert result["delta"] == pytest.approx(0.2)
    assert result["interval"] == pytest.approx([0.2, 0.2])


def test_independent_source_alignment_uses_native_sample_clock() -> None:
    rng = np.random.default_rng(12)
    full = rng.normal(size=60_000)
    for start in (11_237, 35_123):
        result = align(full, full[start : start + 9_000])
        assert result["valid"]
        assert result["offset"] == pytest.approx(start / 44100)
        assert result["correlation"] == pytest.approx(1.0)


def test_alignment_rejects_repeated_indistinguishable_sections() -> None:
    clip = np.random.default_rng(9).normal(size=8_000)
    full = np.concatenate((np.zeros(10_000), clip, np.zeros(10_000), clip, np.zeros(10_000)))
    result = align(full, clip)
    assert result["correlation"] == pytest.approx(1.0)
    assert not result["valid"]


def test_release_correction_preserves_attacks_and_bounds_next_note() -> None:
    baseline = [
        NoteSpan(60, 0.2, 0.7, 0.8),
        NoteSpan(64, 0.3, 0.6, 0.9),
        NoteSpan(60, 0.8, 1.1, 0.7),
    ]
    alternative = [
        NoteSpan(60, 0.22, 0.95, 0.6),
        NoteSpan(64, 0.6, 0.8, 0.7),
        NoteSpan(60, 0.79, 1.0, 0.9),
    ]
    amended = release_correction(baseline, alternative, 1.0, 1.5)
    assert [(n.pitch, n.start, n.score) for n in amended] == [
        (n.pitch, n.start, n.score) for n in baseline
    ]
    assert [n.end for n in amended] == pytest.approx([0.8, 0.6, 1.0])
