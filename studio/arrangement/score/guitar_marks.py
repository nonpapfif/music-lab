"""Retain only guitar articulation evidence compatible with the realized score note."""

from math import isfinite

from acoustic.guitar_motion import MOTION_KINDS, MOTION_METHOD
from acoustic.guitar_pm_clock import STRICT_PALM_ENABLED
from acoustic.guitar_techniques import METHOD, STRICT_METHOD
from acoustic.transcription_instruments import source_family
from arrangement.domain import Record

LABELS = {"palm_mute": "P.M."}


def guitar_marks(
    phrase: Record,
    assignment: Record | None,
    durations: tuple[float, ...],
    *,
    enabled: bool = False,
    pull_off_enabled: bool = False,
) -> dict[tuple[int, int], list[str]]:
    if (
        not assignment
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
        if not isinstance(item, dict):
            continue
        method = item.get("method")
        if method not in (METHOD, STRICT_METHOD, MOTION_METHOD):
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
            or (method == METHOD and (not enabled or kind != "palm_mute"))
            or (method == STRICT_METHOD and (not STRICT_PALM_ENABLED or kind != "palm_mute"))
            or (method == MOTION_METHOD and (not pull_off_enabled or kind not in MOTION_KINDS))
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
        if method in (METHOD, STRICT_METHOD):
            label = LABELS[kind]
        elif kind == "vibrato":
            label = "Vib."
        elif kind == "bend":
            amount, release = item.get("amount"), item.get("release")
            if type(amount) is not int or amount not in (1, 2) or type(release) is not bool:
                continue
            if shapes[0][1] <= 0:
                continue
            label = ("Bend 1/2" if amount == 1 else "Bend full") + (" + release" if release else "")
        else:
            other, other_pitch = item.get("other_step"), item.get("other_pitch")
            if (
                type(other) is not int
                or type(other_pitch) is not int
                or not 0 <= other < min(len(assignment["cells"]), len(durations))
                or other >= len(phrase["cells"])
                or other in phrase.get("musician_edited_steps", [])
                or phrase["cells"][other] != [other_pitch]
                or assignment["cells"][other] != [other_pitch]
                or other_pitch in assignment["continuations"][other]
                or (kind == "slide" and other <= step)
                or (kind != "slide" and other >= step)
            ):
                continue
            other_shape = assignment["technique"][other].get("string_fret", [])
            if len(shapes) != 1 or len(other_shape) != 1 or shapes[0][0] != other_shape[0][0]:
                continue
            first, last = sorted((step, other))
            earlier = pitch if first == step else other_pitch
            if any(
                i in phrase.get("musician_edited_steps", [])
                or assignment["cells"][i] != [earlier]
                or earlier not in assignment["continuations"][i]
                or assignment["technique"][i].get("string_fret", [])
                != (shapes if first == step else other_shape)
                for i in range(first + 1, last)
            ):
                continue
            if kind == "slide":
                direction = "up" if other_pitch > pitch else "down"
                if other_pitch == pitch:
                    continue
                label = f"Slide {direction} to fret {other_shape[0][1]}"
            elif kind == "hammer_on" and pitch > other_pitch:
                label = f"H from fret {other_shape[0][1]}"
            elif kind == "pull_off" and pitch < other_pitch:
                label = f"P from fret {other_shape[0][1]}"
            else:
                continue
        labels = marks.setdefault((step, pitch), [])
        if label not in labels:
            labels.append(label)
    return marks
