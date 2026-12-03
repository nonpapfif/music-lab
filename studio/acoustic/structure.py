"""Rank arrangement material using within-song recurrence, activity and contrast."""

from collections import defaultdict
from typing import Any

import numpy as np

from .section_features import estimate_sections, section_candidates

__all__ = ["estimate_sections", "rank_phrases", "section_candidates"]


def _shape(phrase: dict[str, Any]) -> tuple[tuple[int, ...], ...]:
    cells = phrase["cells"] or []
    first = next((min(c) for c in cells if c), 0)
    return tuple(tuple(sorted(n - first for n in cell)) for cell in cells)


def rank_phrases(phrases: list[dict[str, Any]], timeline: list[dict[str, Any]]) -> None:
    repetitions: dict[tuple[str, tuple[tuple[int, ...], ...]], set[int]] = defaultdict(set)
    for p in phrases:
        repetitions[p["instrument"], _shape(p)].add(p["bar"])
    occupied: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for p in phrases:
        cells = p["cells"] or []
        notes = [n for c in cells for n in c]
        shape = _shape(p)
        repeats = repetitions[p["instrument"], shape]
        distinct = len(set(notes))
        activity = sum(bool(c) for c in cells) / max(len(cells), 1)
        attacks = sum(any(n not in held for n in c) for c, held in zip(cells, p["continuations"]))
        contrast = min(1.0, (max(notes) - min(notes)) / 12) if notes else 0.0
        recurrence = min(1.0, (len(repeats) - 1) / 2)
        if len(repeats) > 0.8 * len(timeline):
            recurrence *= 0.45
        prominence = float(np.clip((p["relative_bar_db"] + 30) / 30, 0, 1))
        melodic = (
            distinct >= 3
            and contrast >= 0.24
            and attacks >= 3
            and p["role"] in {"melody", "pulse", "harmony"}
            and all(len(c) <= 1 for c in cells)
        )
        p["base_role"] = p["role"]
        if melodic and len(repeats) >= 2 and len(repeats) <= 0.8 * len(timeline):
            p["role"] = "hook"
        if notes:
            occupied[p["bar"]].append(p)
        importance = (
            0.14
            + 0.22 * prominence
            + 0.2 * recurrence
            + 0.15 * activity
            + 0.16 * contrast
            + 0.13 * min(1.0, attacks / 4)
        )
        unresolved = "unknown" in p["cell_states"] and prominence > 0.40 and p["bar_rms_dbfs"] > -45
        p["importance"] = round(
            importance if notes else (0.3 + 0.35 * prominence if unresolved else 0.0), 3
        )
        p["ranking_evidence"] = {
            "activity": round(activity, 3),
            "attacks": attacks,
            "contour_semitones": max(notes) - min(notes) if notes else 0,
            "similar_bars": sorted(repeats)[:24],
            "similar_bar_count": len(repeats),
            "relative_bar_db": p["relative_bar_db"],
            "duplicate_of": None,
        }
        p["required"] = bool(notes or unresolved) and p["role"] in {
            "melody",
            "bass",
            "drums",
            "hook",
        }
        p["review_required"] = bool(unresolved and p["required"])
        p["review_cue"] = (
            "Listen to active source; some notes are unresolved." if p["review_required"] else None
        )
    for group in occupied.values():
        seen: dict[tuple[tuple[int, ...], ...], dict[str, Any]] = {}
        for p in sorted(group, key=lambda item: -item["importance"]):
            cells = tuple(tuple(sorted(c)) for c in p["cells"])
            if p["role"] == "drums":
                continue
            if cells in seen:
                p["ranking_evidence"]["duplicate_of"] = seen[cells]["id"]
                p["importance"] = round(0.45 * p["importance"], 3)
                p["required"] = False
            else:
                seen[cells] = p
