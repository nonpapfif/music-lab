"""One-to-one ground-truth note scoring with explicit error accounting."""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np


def score(reference: list[dict[str, Any]], estimate: list[dict[str, Any]]) -> dict[str, Any]:
    transcription = importlib.import_module("mir_eval.transcription")

    def match(
        r: list[dict[str, Any]],
        e: list[dict[str, Any]],
        mode: str,
        offset: bool = False,
    ) -> list[tuple[int, int]]:
        def pitch(note: dict[str, Any]) -> float:
            if mode == "class":
                return float(round(note["pitch"]) % 12)
            if mode == "onset":
                return 0.0
            if mode == "tab":
                return float(32 * note["string"] + note["fret"])
            return float(note["pitch"])

        if not r or not e:
            return []
        return transcription.match_notes(
            np.array([[n["start"], n["end"]] for n in r]),
            np.array([440 * 2 ** ((pitch(n) - 69) / 12) for n in r]),
            np.array([[n["start"], n["end"]] for n in e]),
            np.array([440 * 2 ** ((pitch(n) - 69) / 12) for n in e]),
            onset_tolerance=0.05,
            pitch_tolerance=50.0,
            offset_ratio=0.2 if offset else None,
            offset_min_tolerance=0.05,
            strict=False,
        )

    def remaining(
        r: list[dict[str, Any]], e: list[dict[str, Any]], pairs: list[tuple[int, int]]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        used_r = {i for i, _ in pairs}
        used_e = {j for _, j in pairs}
        return (
            [n for i, n in enumerate(r) if i not in used_r],
            [n for j, n in enumerate(e) if j not in used_e],
        )

    def p_r_f1(count: int) -> dict[str, float]:
        n, m = len(reference), len(estimate)
        return {
            "precision": count / m if m else 0.0,
            "recall": count / n if n else 0.0,
            "f1": 2 * count / (n + m) if n + m else 0.0,
        }

    exact = match(reference, estimate, "pitch")
    offset = match(reference, estimate, "pitch", offset=True)
    r, e = remaining(reference, estimate, exact)
    octave = match(r, e, "class")
    r, e = remaining(r, e, octave)
    wrong_class = match(r, e, "onset")
    r, e = remaining(r, e, wrong_class)
    result = {
        "reference_count": len(reference),
        "estimate_count": len(estimate),
        "onset_matches": len(exact),
        "offset_matches": len(offset),
        "onset": p_r_f1(len(exact)),
        "offset": p_r_f1(len(offset)),
        "octave_errors": len(octave),
        "pitch_class_errors": len(wrong_class),
        "misses_after_pitch_errors": len(r),
        "extras_after_pitch_errors": len(e),
    }
    if reference and estimate and all("string" in n for n in reference + estimate):
        tabs = match(reference, estimate, "tab")
        result["tab_matches"] = len(tabs)
        result["tab"] = p_r_f1(len(tabs))
    return result
