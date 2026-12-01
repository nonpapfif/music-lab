"""Estimate section boundaries from bar activity and optional phrase evidence."""

from collections import Counter
from typing import Any

import numpy as np

from .section_features import BarSimilarity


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
