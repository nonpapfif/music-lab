"""Retain only guitar articulation evidence compatible with the realized score note."""

from math import isfinite

from acoustic.guitar_techniques import METHOD
from acoustic.transcription_instruments import source_family
from arrangement.domain import Record

LABELS = {"palm_mute": "P.M."}


def guitar_marks(
    phrase: Record,
    assignment: Record | None,
    durations: tuple[float, ...],
    *,
    enabled: bool = False,
) -> dict[tuple[int, int], list[str]]:
    if (
        not enabled
        or not assignment
        or assignment["instrument"] != "guitar"
        or source_family(assignment.get("source_instrument")) != "guitar"
        or source_family(phrase.get("instrument")) != "guitar"
    ):
        return {}
    evidence = phrase.get("guitar_technique_evidence")
    if not isinstance(evidence, list):
        return {}
    marks: dict[tuple[int, int], list[str]] = {}
    for item in evidence:
        if not isinstance(item, dict) or item.get("method") != METHOD:
            continue
        step, pitch, kind, score = (
            item.get("step"),
            item.get("pitch"),
            item.get("kind"),
            item.get("score"),
        )
        if (
            type(step) is not int
            or type(pitch) is not int
            or not isinstance(kind, str)
            or kind not in LABELS
            or not isinstance(score, (int, float))
            or isinstance(score, bool)
            or not isfinite(score)
            or score < 1
            or not 0 <= step < min(len(assignment["cells"]), len(durations))
            or step in phrase.get("musician_edited_steps", [])
            or not phrase.get("cells")
            or step >= len(phrase["cells"])
            or phrase["cells"][step] != [pitch]
            or assignment["cells"][step] != [pitch]
            or pitch in assignment["continuations"][step]
        ):
            continue
        shapes = assignment["technique"][step].get("string_fret", [])
        if not shapes:
            continue
        labels = marks.setdefault((step, pitch), [])
        label = LABELS[kind]
        if label not in labels:
            labels.append(label)
    return marks
