"""Bar-level self-similarity from estimated harmony, rhythm and ensemble activity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import signal
from scipy.spatial.distance import cdist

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
