"""High-precision, note-linked guitar articulation estimates on the source clock."""

from bisect import bisect_left
from typing import Any

from acoustic.features import Audio
from acoustic.guitar_motion import MOTION_KINDS, MOTION_METHOD, motion_marks, motions
from acoustic.guitar_pm_clock import (
    STRICT_PALM_ENABLED,
    attack_anchors,
    clock_pass,
    refined_physical,
)
from acoustic.guitar_technique_features import FEATURES, Candidate, candidates
from acoustic.note_model import NoteSpan

Record = dict[str, Any]
# New attack-clock precision gate requires reanalysis of earlier PM evidence.
METHOD = "guitar-articulation-v3"
LEGACY_METHOD = "guitar-articulation-v2"
STRICT_METHOD = "guitar-articulation-strict-v1"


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


def detect(x: Audio, notes: list[NoteSpan], *, strict: bool = False) -> list[Record]:
    marks = []
    for c in candidates(x, notes):
        if not refined_physical(dict(zip(FEATURES, c.features)), strict):
            continue
        attack = attack_anchors(x, c.note).get("attack35")
        if attack is not None:
            marks.append(
                {
                    "pitch": c.note.pitch,
                    "start": c.note.start,
                    "end": c.note.end,
                    "kind": "palm_mute",
                    "score": 1.0,
                    "attack_anchor": attack,
                    "method": STRICT_METHOD if strict else METHOD,
                }
            )
    return marks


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
        kind = mark["kind"]
        method = mark.get("method")
        motion = method == MOTION_METHOD and kind in MOTION_KINDS
        palm = kind == "palm_mute" and method in (METHOD, STRICT_METHOD, LEGACY_METHOD)
        if not palm and not motion:
            continue
        index = position(mark["start"])
        pitch = mark["pitch"]
        if method in (METHOD, STRICT_METHOD):
            attack = mark.get("attack_anchor")
            if (
                not isinstance(attack, (int, float))
                or isinstance(attack, bool)
                or not clock_pass(mark["start"], starts[index], attack, method == STRICT_METHOD)
            ):
                continue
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
        if motion:
            if kind == "bend" and (
                mark["motion_end"] > mark["end"] + 0.06
                or any(
                    (n.start != mark["start"] or n.pitch != pitch)
                    and n.start < mark["motion_end"]
                    and n.end > mark["start"] + 0.04
                    for n in notes
                )
            ):
                # Never print a bend against an unmerged separate target note.
                continue
            if kind in {"slide", "hammer_on", "pull_off"}:
                other_start = mark["target_start"] if kind == "slide" else mark["source_start"]
                other_pitch = mark["target_pitch"] if kind == "slide" else mark["source_pitch"]
                other_index = position(other_start)
                other_bar, other_step = bar_steps[other_index]
                if (
                    other_bar != bar
                    or other_step == step
                    or other_step >= len(phrase["cells"])
                    or counts.get((other_index, other_pitch)) != 1
                    or phrase["cells"][other_step] != [other_pitch]
                    or other_pitch in phrase["continuations"][other_step]
                    or (kind == "slide" and other_step <= step)
                    or (kind != "slide" and other_step >= step)
                ):
                    continue
                earlier_step, later_step = sorted((step, other_step))
                earlier_pitch = pitch if earlier_step == step else other_pitch
                if any(
                    phrase["cells"][i] != [earlier_pitch]
                    or earlier_pitch not in phrase["continuations"][i]
                    for i in range(earlier_step + 1, later_step)
                ):
                    continue
                mark = {**mark, "other_step": other_step, "other_pitch": other_pitch}
        phrase.setdefault("guitar_technique_evidence", []).append({"step": step, **mark})


def add_technique_evidence(
    x: Audio, phrases: list[Record], timeline: list[Record], notes: list[NoteSpan]
) -> None:
    project(phrases, timeline, notes, detect(x, notes))


def add_motion_evidence(
    x: Audio, phrases: list[Record], timeline: list[Record], notes: list[NoteSpan]
) -> None:
    if MOTION_KINDS:
        project(phrases, timeline, notes, motion_marks(motions(x, notes), notes))


def add_strict_palm_evidence(
    x: Audio, phrases: list[Record], timeline: list[Record], notes: list[NoteSpan]
) -> None:
    if STRICT_PALM_ENABLED:
        project(phrases, timeline, notes, detect(x, notes, strict=True))
