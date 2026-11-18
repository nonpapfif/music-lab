"""Rank arrangement material using within-song recurrence, activity and contrast."""

from collections import Counter, defaultdict
from typing import Any

import numpy as np

from .section_features import BarSimilarity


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


def section_candidates(
    timeline: list[dict[str, Any]], energies: list[float], phrases: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    hooks = Counter(p["bar"] for p in phrases if p["role"] == "hook" and p["required"])
    similarity = BarSimilarity.from_phrases(phrases, len(timeline))
    novelty_peaks = similarity.boundaries()
    blocks: list[int] = [0]
    for i in range(1, len(timeline)):
        change = i >= 2 and abs(np.mean(energies[i : i + 2]) - np.mean(energies[i - 2 : i])) >= 5
        hook_change = bool(hooks[i + 1]) != bool(hooks[i])
        transition = timeline[i].get("kind") != timeline[i - 1].get("kind")
        # Isolated hook candidates in long songs are a phrase cue, not a section edge.
        if len(timeline) > 10:
            hook_change = hook_change and bool(i in novelty_peaks or change)
        near_peak = any(abs(i - peak) <= 1 for peak in novelty_peaks)
        if (
            transition
            or i in novelty_peaks
            or hook_change
            or (not near_peak and i - blocks[-1] >= 3 and change)
        ):
            blocks.append(i)
    sections = []
    for j, (a, b) in enumerate(zip(blocks, [*blocks[1:], len(timeline)])):
        hook_count = sum(bool(hooks[i + 1]) for i in range(a, b))
        chorus = hook_count >= 2 and np.median(energies[a:b]) >= np.median(energies) - 1
        name = (
            "Chorus candidate" if chorus else "Hook passage" if hook_count else f"Section {j + 1}"
        )
        sections.append(
            {
                "name": name,
                "start_bar": a + 1,
                "end_bar": b,
                "start": timeline[a]["start"],
                "end": timeline[b - 1]["end"],
                "evidence": {
                    "recurring_hook_bars": hook_count,
                    "boundary_novelty": round(float(similarity.novelty[a]), 4),
                    "median_rms_dbfs": round(float(np.median(energies[a:b])), 2),
                },
            }
        )
    chance = float(np.median(similarity.distance))
    for j, current in enumerate(sections):
        a, b = current["start_bar"] - 1, current["end_bar"]
        matches = []
        for k, other in enumerate(sections):
            if k == j:
                continue
            c, d = other["start_bar"] - 1, other["end_bar"]
            error = similarity.compare(a, b, c, d)
            if error is not None and error < min(0.30, 0.68 * chance):
                matches.append({"section": k + 1, "start_bar": c + 1, "distance": round(error, 4)})
        current["evidence"]["similar_passages"] = sorted(matches, key=lambda m: m["distance"])[:4]
        width = min(4, b - a)
        excerpt = None
        if width >= 3:
            errors = [
                (float(np.mean(np.diagonal(similarity.distance[a : a + width, k : k + width]))), k)
                for k in range(len(timeline) - width + 1)
                if k + width <= a or k >= b
            ]
            if errors:
                error, k = min(errors)
                if error < min(0.32, 0.65 * chance):
                    excerpt = {
                        "source_start_bar": a + 1,
                        "matching_start_bar": k + 1,
                        "bars": width,
                        "distance": round(error, 4),
                    }
        current["evidence"]["recurring_excerpt"] = excerpt
        if matches and current["name"].startswith("Section"):
            current["name"] = "Repeated passage candidate"
        if timeline[a].get("kind") in {"pickup", "preroll"}:
            current["name"] = timeline[a]["kind"].title()
    return sections
