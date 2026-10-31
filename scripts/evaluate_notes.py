from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import mir_eval.transcription
import numpy as np
from numpy.typing import NDArray

KINDS = ("performed", "effect_pitch", "effect_repeat")


def read_notes(path: Path) -> list[dict[str, Any]]:
    notes = []
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            start = float(row["start_seconds"])
            end = float(row["end_seconds"])
            pitch = float(row["midi_pitch"])
            kind = row["kind"]
            if not np.isfinite([start, end, pitch]).all():
                raise ValueError("Note values must be finite")
            if start < 0 or end <= start or not 0 <= pitch <= 127 or kind not in KINDS:
                raise ValueError(f"Invalid note: {row}")
            notes.append(
                {"start_seconds": start, "end_seconds": end, "midi_pitch": pitch, "kind": kind}
            )
    return notes


def note_arrays(notes: list[dict[str, Any]]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    intervals = np.array([[n["start_seconds"], n["end_seconds"]] for n in notes], dtype=float)
    pitches = np.array([440 * 2 ** ((n["midi_pitch"] - 69) / 12) for n in notes], dtype=float)
    return intervals.reshape(-1, 2), pitches


def score_notes(
    reference: list[dict[str, Any]],
    estimate: list[dict[str, Any]],
    onset_tolerance: float,
    with_offset: bool,
) -> dict[str, Any]:
    matches = []
    if reference and estimate:
        ref_intervals, ref_pitches = note_arrays(reference)
        est_intervals, est_pitches = note_arrays(estimate)
        matches = mir_eval.transcription.match_notes(
            ref_intervals,
            ref_pitches,
            est_intervals,
            est_pitches,
            onset_tolerance=onset_tolerance,
            pitch_tolerance=50.0,
            offset_ratio=0.2 if with_offset else None,
            offset_min_tolerance=0.05,
        )
    true_positives = len(matches)
    precision = true_positives / len(estimate) if estimate else 0.0
    recall = true_positives / len(reference) if reference else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    applicable = bool(reference or estimate)
    return {
        "reference_notes": len(reference),
        "estimated_notes": len(estimate),
        "matched_notes": true_positives,
        "false_positives": len(estimate) - true_positives,
        "false_negatives": len(reference) - true_positives,
        "precision": precision if applicable else None,
        "recall": recall if applicable else None,
        "f1": f1 if applicable else None,
    }


def evaluate(reference: list[dict[str, Any]], estimate: list[dict[str, Any]]) -> dict[str, Any]:
    report = {}
    for kind in KINDS:
        ref = [n for n in reference if n["kind"] == kind]
        est = [n for n in estimate if n["kind"] == kind]
        report[kind] = {
            str(ms): {
                "onset": score_notes(ref, est, ms / 1000, False),
                "onset_offset": score_notes(ref, est, ms / 1000, True),
            }
            for ms in (10, 25, 50)
        }
    return {
        "by_kind_and_onset_tolerance_ms": report,
        "pitch_tolerance_cents": 50,
        "offset_tolerance": "max(50 ms, 20 percent of reference duration)",
        "limits": "Discrete notes only; continuous pitch and strum grouping are not scored",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate labeled discrete-note CSV files")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--estimate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(read_notes(args.reference), read_notes(args.estimate))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Note evaluation saved: {args.output}")
