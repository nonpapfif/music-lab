"""High-precision, note-linked guitar articulation estimates on the source clock."""

from bisect import bisect_left
from typing import Any

from acoustic.features import Audio
from acoustic.guitar_technique_features import FEATURES, Candidate, candidates
from acoustic.note_model import NoteSpan

Record = dict[str, Any]
# Earlier evidence did not distinguish dedicated recordings from separator estimates.
METHOD = "guitar-articulation-v2"


def technique_scores(candidate: Candidate) -> dict[str, float]:
    """Scores at least 1 pass the frozen multi-feature gates, not probabilities."""
    f = dict(zip(FEATURES, candidate.features))
    scores: dict[str, float] = {}
    # The frozen vibrato candidate failed the independent-player precision gate.
    # Do not print it, even though some pitch contours are convincing.
    if (
        abs(f["initial"]) <= 0.35
        and f["periodicity"] >= 0.9
        and f["continuity"] >= 0.5
        and f["range"] <= 0.5
        and f["crest"] >= 8
        and f["preceding_energy"] <= -10
    ):
        scores["palm_mute"] = min(f["decay_80"] / 4, f["decay_160"] / 10)
    return {kind: score for kind, score in scores.items() if score >= 1.0}


def detect(x: Audio, notes: list[NoteSpan]) -> list[Record]:
    return [
        {
            "pitch": c.note.pitch,
            "start": c.note.start,
            "end": c.note.end,
            "kind": kind,
            "score": round(score, 4),
        }
        for c in candidates(x, notes)
        for kind, score in technique_scores(c).items()
    ]


def project(
    phrases: list[Record], timeline: list[Record], notes: list[NoteSpan], marks: list[Record]
) -> None:
    """Attach only to the exact original attack; no new pitches or durations."""
    if not marks or not timeline:
        return
    starts = [time for bar in timeline for time in bar["cell_starts"]]
    boundaries = [*starts, timeline[-1]["end"]]
    bar_steps = [(bar["bar"], step) for bar in timeline for step in range(len(bar["cell_starts"]))]

    def position(onset: float) -> int:
        right = bisect_left(boundaries, onset)
        if right == 0 or (
            right < len(boundaries) and boundaries[right] - onset < onset - boundaries[right - 1]
        ):
            return min(right, len(starts) - 1)
        return min(right - 1, len(starts) - 1)

    # A grid collision means the written attack cannot distinguish the raw notes.
    counts: dict[tuple[int, int], int] = {}
    for n in notes:
        key = position(n.start), n.pitch
        counts[key] = counts.get(key, 0) + 1
    by_bar = {p["bar"]: p for p in phrases if p.get("cells")}
    for mark in marks:
        if mark["kind"] != "palm_mute":
            continue
        index = position(mark["start"])
        pitch = mark["pitch"]
        if counts.get((index, pitch)) != 1:
            continue
        bar, step = bar_steps[index]
        phrase = by_bar.get(bar)
        if (
            phrase is None
            or step >= len(phrase["cells"])
            or phrase["cells"][step] != [pitch]
            or pitch in phrase["continuations"][step]
        ):
            continue
        phrase.setdefault("guitar_technique_evidence", []).append(
            {"step": step, **mark, "method": METHOD}
        )


def add_technique_evidence(
    x: Audio, phrases: list[Record], timeline: list[Record], notes: list[NoteSpan]
) -> None:
    project(phrases, timeline, notes, detect(x, notes))
