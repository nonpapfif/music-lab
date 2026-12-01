from __future__ import annotations

import numpy as np

from scripts.audit_research import error_details, onset_decode
from scripts.research_model import HOP, PITCHES, SR, decode


def test_onset_gate_removes_sustain_only_and_early_attack_candidates() -> None:
    prediction = np.zeros((9, PITCHES, 60), dtype=np.float32)
    prediction[0, 20, 10:45] = 0.9
    prediction[1, 20, 20] = 0.9
    prediction[0, 25, 10:45] = 0.9
    original = decode(prediction, 0)
    gated = onset_decode(prediction, 0, 0.5, 0.3)
    assert len(original) == 3
    assert len(gated) == 1
    assert gated[0]["midi_pitch"] == 56
    assert gated[0]["start_seconds"] == 20 * HOP / SR


def test_onset_at_active_boundary_is_preserved() -> None:
    prediction = np.zeros((9, PITCHES, 60), dtype=np.float32)
    prediction[0, 20, 10:45] = 0.9
    prediction[1, 20, 10] = 0.9
    notes = onset_decode(prediction, 0, 0.5, 0.3)
    assert len(notes) == 1
    assert notes[0]["start_seconds"] == 10 * HOP / SR


def test_error_buckets_account_for_every_unmatched_estimate() -> None:
    reference = [{"start_seconds": 0.2, "end_seconds": 0.8, "midi_pitch": 60, "kind": "performed"}]
    estimate = [
        {"start_seconds": s, "end_seconds": s + 0.1, "midi_pitch": p, "kind": "performed"}
        for s, p in ((0.2, 60), (0.3, 60), (0.5, 72), (0.5, 79), (0.5, 61))
    ]
    result = error_details(reference, estimate)
    assert result["baseline"]["matched_notes"] == 1
    assert result["false_positive_categories"] == {
        "onset_50_to_200ms": 1,
        "octave_candidate": 1,
        "upper_harmonic_candidate": 1,
        "other_pitch_or_unlabeled": 1,
    }
    counted = sum(result["false_positive_categories"].values())
    assert counted == result["baseline"]["false_positives"]
