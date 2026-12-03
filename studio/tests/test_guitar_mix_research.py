from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pytest

from acoustic.note_model import NoteSpan
from research.guitar_mix_data import clip_notes, compose, rms
from research.guitar_mix_notes import (
    STEP,
    Policy,
    attribute,
    backing_dominant_extras,
    decode_policy,
    energy_ratio,
    onset_f1,
    paired_interval,
    pitch_energy,
)
from research.guitar_mix_specialist import combine


def test_controlled_mix_does_not_clip_and_uses_shared_gain() -> None:
    guitar = np.ones((50, 2))
    backing = np.full((50, 2), 0.7)
    clean, interference, mix = compose(guitar, backing, -6)
    assert np.max(np.abs(mix)) <= 0.9 + 1e-12
    assert np.allclose(clean + interference, mix)
    assert 20 * np.log10(rms(clean) / rms(interference)) == pytest.approx(-6)
    assert clip_notes(
        [
            {"pitch": 40, "start": 0.2, "end": 1.5},
            {"pitch": 45, "start": 1.0, "end": 1.3},
        ],
        1.0,
    ) == [{"pitch": 40, "start": 0.2, "end": 1.0}]


def test_onset_matching_is_one_to_one_and_inclusive() -> None:
    ref = [{"pitch": 40, "start": 1.0}, {"pitch": 40, "start": 1.06}]
    est = [NoteSpan(40, 1.05, 1.2, 0.7), NoteSpan(52, 1.06, 1.2, 0.7)]
    assert onset_f1(ref, est) == 0.5
    assert onset_f1(ref[:1], est[:1]) == 1


def test_onset_anchor_and_bleed_gate_keep_clock_and_true_candidate() -> None:
    activity = np.zeros((90, 88))
    attacks = np.zeros_like(activity)
    activity[10:35, 19] = 0.7
    activity[10:35, 24] = 0.7
    attacks[8, (19, 24)] = 0.9
    guitar = np.ones_like(activity)
    other = guitar.copy()
    other[:, 24] = 10
    data = {
        "activity": activity,
        "attacks": attacks,
        "count": 22050,
        "guitar_energy": guitar,
        "other_energy": other,
    }
    base = decode_policy(data, Policy())
    assert [n.pitch for n in base] == [40, 45]
    shifted = decode_policy(data, Policy(anchor=4, bleed=0.2))
    assert shifted == [NoteSpan(40, 8 * STEP, base[0].end, base[0].score)]
    assert energy_ratio(base[1], guitar, other) == pytest.approx(0.1)
    assert decode_policy(data, Policy(anchor=4, dominance_min=1.0)) == base
    assert decode_policy(data, Policy(anchor=4, dominance_max=0.5))[0].start == 8 * STEP


def test_onset_first_allows_short_dropout_and_separate_attacks() -> None:
    activity = np.zeros((90, 88))
    attacks = np.zeros_like(activity)
    activity[10:35, 19] = 0.8
    activity[19, 19] = 0.0
    attacks[(10, 25), 19] = 0.9
    data = {"activity": activity, "attacks": attacks, "count": 22050}
    notes = decode_policy(data, Policy(method="onset", gap=2))
    assert [(n.pitch, n.start) for n in notes] == [(40, 10 * STEP), (40, 25 * STEP)]
    assert notes[0].end == notes[1].start
    assert notes[1].end == 35 * STEP


def test_harmonic_features_discriminate_pitch_and_amplitude() -> None:
    time = np.arange(22050) / 22050
    tone = np.sin(2 * np.pi * 110 * time)
    energy = pitch_energy(tone)
    assert energy[30, 45 - 21] > 3 * energy[30, 48 - 21]
    assert np.allclose(pitch_energy(tone * 0.2), energy * 0.2)


def test_error_accounting_and_model_combination() -> None:
    pytest.importorskip("mir_eval")
    first, second, spill, unknown = [
        asdict(NoteSpan(pitch, time, time + 0.2, 0.8))
        for pitch, time in [(40, 0.1), (45, 0.6), (60, 1.0), (62, 1.4)]
    ]
    diagnostics = attribute(
        [first, second],
        [first, spill, unknown],
        [first, second, unknown],
        [dict(spill, family="keys")],
    )
    assert diagnostics["separation_associated_misses"] == 1
    assert diagnostics["extra_associated_with_other_reference"] == {"keys": 1}
    assert diagnostics["extra_also_in_clean"] == 1
    assert diagnostics["extra_unexplained"] == 0
    assert combine([first, second], [first, spill], "intersection") == [first]
    assert combine([first, second], [first, spill], "union") == [first, second, spill]
    energies = {name: np.ones((200, 88)) for name in ("guitar", "bass", "vocals")}
    energies["vocals"][:, 60 - 21] = 6
    assert backing_dominant_extras(
        [first, second], [first, spill, unknown], [first, second, unknown], energies
    ) == {"vocals": 1}


def test_paired_cluster_interval_preserves_pairing() -> None:
    rows = [
        {
            "cluster": cluster,
            "baseline": {"onset": {"f1": 0.5}},
            "candidate": {"onset": {"f1": 0.6}},
        }
        for cluster in ["a", "b", "b"]
    ]
    assert paired_interval(rows) == pytest.approx((0.1, 0.1, 0.1))
