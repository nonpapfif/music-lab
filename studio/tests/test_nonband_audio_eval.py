"""Frozen family-aware note evaluation and interval regression tests."""

import pytest

from research.nonband_audio.compare import paired
from research.nonband_audio.evaluate import counts


def test_count_is_one_to_one_and_family_identity_is_independent() -> None:
    ref = [{"family": "strings", "start": 1.0, "pitch": 60}]
    est = [{"family": "other", "start": 1.01, "pitch": 60}] * 2
    assert counts(ref, est) == (1, 2, 1)
    assert counts(ref, est, by_family=True) == (1, 2, 0)
    assert counts(ref, [{"family": "strings", "start": 1.01, "pitch": 72}]) == (1, 1, 0)
    assert counts(
        ref, [{"family": "strings", "start": 1.01, "pitch": 72}], pitch_class=True, by_family=True
    ) == (1, 1, 1)


def test_paired_records_require_same_track_and_reference_count() -> None:
    before = [{"track": "a", "transcription": {"nonband": [3, 3, 1]}}]
    after = [{"track": "a", "transcription": {"nonband": [3, 3, 2]}}]
    result = paired(before, after, "transcription", "nonband")
    assert result["delta_micro_f1"] == pytest.approx(1 / 3)
    assert result["micro_interval"] == pytest.approx([1 / 3, 1 / 3])
    with pytest.raises(ValueError):
        paired(
            before,
            [{"track": "b", "transcription": {"nonband": [3, 3, 2]}}],
            "transcription",
            "nonband",
        )
    with pytest.raises(ValueError):
        paired(
            before,
            [{"track": "a", "transcription": {"nonband": [4, 3, 2]}}],
            "transcription",
            "nonband",
        )


def test_joint_projection_distinguishes_source_families() -> None:
    import numpy as np

    from research.nonband_audio.family_references import project

    time = np.arange(1000) / 1000
    strings = np.sin(2 * np.pi * 3 * time)[:, None]
    brass = np.sin(2 * np.pi * 7 * time)[:, None]
    projection = project({"strings": strings, "brass": brass}, 0.8 * strings + 0.1 * brass)
    assert projection["source_gain"] == pytest.approx({"strings": 0.8, "brass": 0.1})
    assert projection["residual_rms"] < 1e-10


def test_timbre_feature_tracks_pitch_and_is_finite() -> None:
    # The scalar feature set is a research diagnostic; no model weight is required.
    import numpy as np

    from acoustic.features import RATE
    from acoustic.note_model import NoteSpan
    from research.nonband_audio.timbre import features

    time = np.arange(RATE) / RATE
    audio = 0.4 * np.sin(2 * np.pi * 440 * time)
    span = NoteSpan(69, 0.1, 0.9, 0.9)
    result = features(audio, span)
    assert len(result) == 29
    assert np.isfinite(result).all()
    assert result[-1] == pytest.approx(69 / 24)
    assert features(np.zeros_like(audio), span) == []


def test_combined_trial_prefers_only_supported_overlapping_family_notes() -> None:
    import numpy as np

    from acoustic.features import RATE
    from acoustic.note_model import NoteSpan
    from research.nonband_audio.combined_trial import is_duplicate, suppress, suppress_cross_family

    time = np.arange(RATE) / RATE
    tone = np.sin(2 * np.pi * 440 * time)
    note = NoteSpan(69, 0.1, 0.4, 0.8)
    coincident = NoteSpan(69, 0.12, 0.43, 0.9)
    repeated = NoteSpan(69, 0.5, 0.8, 0.9)
    other_pitch = NoteSpan(70, 0.12, 0.43, 0.9)
    assert is_duplicate(note, coincident)
    assert not is_duplicate(note, repeated)
    assert not is_duplicate(note, other_pitch)
    assert suppress([note, repeated], tone, {"strings": ([coincident], tone)}, 0.5) == [repeated]
    assert suppress([note], tone, {"strings": ([coincident], tone * 0.1)}, 0.5) == [note]
    named = {"strings": ([note], tone), "brass": ([coincident, repeated], tone * 0.1)}
    assert suppress_cross_family(named) == {"strings": [note], "brass": [repeated]}
