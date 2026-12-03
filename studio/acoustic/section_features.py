"""Bar-level self-similarity from estimated harmony, rhythm and ensemble activity."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import signal
from scipy.spatial.distance import cdist

from .audio_sections import bar_descriptors, sections_from_descriptors
from .features import Audio


@dataclass(frozen=True)
class BarSimilarity:
    distance: Audio
    novelty: Audio

    @classmethod
    def from_phrases(cls, phrases: list[dict[str, Any]], count: int) -> BarSimilarity:
        names = sorted({p["instrument"] for p in phrases})
        instruments = {n: i for i, n in enumerate(names)}
        chroma = np.zeros((count, 12))
        rhythm = np.zeros((count, 8))
        texture = np.zeros((count, 2 * len(names)))
        for p in phrases:
            i = p["bar"] - 1
            j = instruments[p["instrument"]]
            if p.get("ranking_evidence", {}).get("duplicate_of"):
                continue
            cells = p["cells"] or []
            held = p["continuations"]
            strength = float(np.clip((p["relative_bar_db"] + 35) / 35, 0.03, 1))
            texture[i, 2 * j] = max(0.0, (p["bar_rms_dbfs"] + 65) / 65)
            texture[i, 2 * j + 1] = sum(bool(c) for c in cells) / max(1, len(cells))
            for k, (c, h) in enumerate(zip(cells, held)):
                beat_bin = min(7, 8 * k // len(cells))
                rhythm[i, beat_bin] += strength * sum(n not in h for n in c) / max(1, len(c))
                if p["role"] != "drums":
                    for n in c:
                        chroma[i, n % 12] += strength / max(len(c), 1)
        # Normalize pitch distribution and pulse strength; retain timbral level changes.
        for view in (chroma, rhythm):
            view /= np.maximum(0.0001, np.linalg.norm(view, axis=1, keepdims=True))
        scale = np.maximum(
            0.20, np.percentile(texture, 90, axis=0) - np.percentile(texture, 10, axis=0)
        )
        texture = np.clip((texture - np.median(texture, axis=0)) / scale, -2, 2)
        distance = (
            0.40 * cdist(chroma, chroma) / np.sqrt(2)
            + 0.20 * cdist(rhythm, rhythm) / np.sqrt(2)
            + 0.40 * cdist(texture, texture) / np.sqrt(max(1, texture.shape[1]))
        )
        novelty = np.zeros(count)
        for k in range(2, count - 1):
            span = min(4, k, count - k)
            left = distance[k - span : k, k - span : k]
            right = distance[k : k + span, k : k + span]
            cross = distance[k - span : k, k : k + span]
            left_mean = left.sum() / (span * (span - 1))
            right_mean = right.sum() / (span * (span - 1))
            novelty[k] = max(0.0, float(cross.mean() - 0.5 * (left_mean + right_mean)))
        return cls(distance, novelty)

    def boundaries(self) -> list[int]:
        if len(self.novelty) < 8:
            return []
        threshold = max(0.055, float(np.median(self.novelty) + 0.55 * np.std(self.novelty)))
        peaks = signal.find_peaks(self.novelty, height=threshold, prominence=0.025, distance=3)[0]
        return [int(i) for i in peaks]

    def compare(self, a: int, b: int, c: int, d: int) -> float | None:
        """Compare nonoverlapping sequences with small length/phase differences."""
        n = min(b - a, d - c)
        if n < 2 or n / max(b - a, d - c) < 0.66:
            return None
        left = np.linspace(a, b - 1, n).round().astype(int)
        right = np.linspace(c, d - 1, n).round().astype(int)
        errors = self.distance[left, right]
        return float(np.mean(errors))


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


def estimate_sections(
    timeline: list[dict[str, Any]],
    energies: list[float],
    phrases: list[dict[str, Any]],
    audio: Audio,
) -> tuple[list[dict[str, Any]], str | None]:
    """Use spectral recurrence on full songs while retaining short-passage evidence."""
    if (
        not 12 <= len(timeline) <= 1024
        or timeline[-1]["end"] - timeline[0]["start"] < 60
        or max(energies) < -60
    ):
        return section_candidates(timeline, energies, phrases), None
    descriptors = bar_descriptors(audio, timeline)
    phrase_distance = (
        BarSimilarity.from_phrases(phrases, len(timeline)).distance if phrases else None
    )
    sections = sections_from_descriptors(timeline, energies, phrases, descriptors, phrase_distance)
    basis = "beat-synchronous chroma, MFCC, band activity and spectral recurrence"
    if sections[0]["evidence"]["functional_model_sha256"] is not None:
        basis += "; local functional role model"
    if phrases:
        basis += "; supporting phrase similarity"
    return sections, basis


def key_section_ranges(
    timeline: list[dict[str, Any]],
    energies: list[float],
    phrases: list[dict[str, Any]],
) -> list[dict[str, int]]:
    """Retain the established local-key windows independently of rehearsal sections."""
    return [
        {"start_bar": section["start_bar"], "end_bar": section["end_bar"]}
        for section in section_candidates(timeline, energies, phrases)
    ]
