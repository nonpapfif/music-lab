"""Note-pair evidence for post-training diagnostics."""

from typing import Any

import mir_eval.transcription

from scripts.evaluate_notes import note_arrays, score_notes

Notes = list[dict[str, Any]]


def matches(reference: Notes, estimate: Notes, tolerance: float) -> list[tuple[int, int]]:
    if not reference or not estimate:
        return []
    ref_intervals, ref_pitches = note_arrays(reference)
    est_intervals, est_pitches = note_arrays(estimate)
    return mir_eval.transcription.match_notes(
        ref_intervals, ref_pitches, est_intervals, est_pitches,
        onset_tolerance=tolerance, pitch_tolerance=50, offset_ratio=None,
    )


def note_scores(reference: Notes, estimate: Notes) -> dict[str, Any]:
    return {
        "onset": score_notes(reference, estimate, 0.05, False),
        "onset_offset": score_notes(reference, estimate, 0.05, True),
    }
