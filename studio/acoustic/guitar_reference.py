"""Read EGSet12 note references and aggregate matched-attack counts."""

import json
import math
from pathlib import Path
from typing import Any

from acoustic.quality_fixture import Attack


def read_references(path: Path) -> list[Attack]:
    annotations = json.loads(path.read_text())["annotations"]
    notes = []
    for group in annotations:
        if group["namespace"] != "note_midi":
            continue
        for row in group["data"]:
            pitch, start = row["value"], row["time"]
            if (
                not float(pitch).is_integer()
                or not 0 <= pitch <= 127
                or not math.isfinite(start)
                or start < 0
            ):
                raise ValueError(f"Invalid note in {path}")
            notes.append(Attack(int(pitch), float(start)))
    if not notes:
        raise ValueError(f"No note_midi observations in {path}")
    return notes


def pool(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    reference, estimated, matches = (
        sum(row[key][k] for row in rows) for k in ("reference", "estimated", "matches")
    )
    return {
        "reference": reference,
        "estimated": estimated,
        "matches": matches,
        "precision": round(matches / max(1, estimated), 4),
        "recall": round(matches / max(1, reference), 4),
        "f1": round(2 * matches / max(1, reference + estimated), 4),
    }
