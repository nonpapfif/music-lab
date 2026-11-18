"""Map source-time note spans to the nearest boundaries of a complete score grid."""

from bisect import bisect_left
from dataclasses import dataclass, field

from .note_model import NoteSpan


@dataclass
class ModelCell:
    scores: dict[int, float] = field(default_factory=dict)
    attacks: set[int] = field(default_factory=set)


class NearestNoteGrid:
    def __init__(self, starts: list[float], end: float, spans: list[NoteSpan]):
        if not starts or any(b <= a for a, b in zip(starts, [*starts[1:], end])):
            raise ValueError("Expected increasing source grid boundaries")
        self.cells = {s: ModelCell() for s in starts}
        self.collisions: list[dict[str, float | int]] = []
        boundaries = [*starts, end]
        for note in spans:
            if note.end <= starts[0] or note.start >= end or note.end <= note.start:
                continue
            first = min(len(starts) - 1, self._nearest(boundaries, note.start))
            stop = max(first + 1, self._nearest(boundaries, note.end))
            onset = self.cells[starts[first]]
            if note.pitch in onset.attacks:
                self.collisions.append(
                    {"pitch": note.pitch, "source_start": note.start, "grid_start": starts[first]}
                )
            onset.attacks.add(note.pitch)
            for i in range(first, stop):
                scores = self.cells[starts[i]].scores
                scores[note.pitch] = max(scores.get(note.pitch, 0.0), note.score)

    @staticmethod
    def _nearest(boundaries: list[float], t: float) -> int:
        right = bisect_left(boundaries, t)
        if right == 0 or (
            right < len(boundaries) and boundaries[right] - t < t - boundaries[right - 1]
        ):
            return right
        return right - 1
