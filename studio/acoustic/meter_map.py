"""Optional user-declared quarter-note meter, beat timestamps and swing."""

from itertools import pairwise
from math import isfinite
from typing import Any


def validate_meter_map(value: dict[str, Any] | None, steps: int | None = None) -> None:
    if value is None:
        return
    if not isinstance(value, dict) or set(value) - {"changes", "beat_times", "swing"}:
        raise ValueError("Meter map must be an object with changes, beat_times or swing")
    changes = value.get("changes", [])
    if not isinstance(changes, list):
        raise TypeError("Meter changes must be an array")
    previous = 0
    for row in changes:
        if (
            not isinstance(row, dict)
            or set(row) != {"measure", "beats"}
            or type(row["measure"]) is not int
            or row["measure"] <= previous
            or type(row["beats"]) is not int
            or not 1 <= row["beats"] <= 16
        ):
            raise ValueError("Meter changes need increasing measure numbers and 1-16 quarter beats")
        previous = row["measure"]
    if "beat_times" in value:
        times = value["beat_times"]
        if (
            not isinstance(times, list)
            or len(times) < 2
            or not all(type(t) in (int, float) and isfinite(t) and t >= 0 for t in times)
            or any(b <= a for a, b in pairwise(times))
        ):
            raise ValueError("beat_times must contain increasing nonnegative prepared seconds")
    if "swing" in value:
        ratio = value["swing"]
        if type(ratio) not in (int, float) or not 0.5 <= ratio <= 0.8:
            raise ValueError("Swing must be the long eighth fraction from 0.5 to 0.8")
        if ratio > 0.5 and steps == 1:
            raise ValueError("Swing requires 2 or 4 steps per beat")


def bar_meter(bar: dict[str, Any], default: int) -> int:
    beats = bar.get("beats_per_bar", default)
    if type(beats) is not int or not 1 <= beats <= 16:
        raise ValueError("Bar meter must be 1-16 quarter beats")
    return beats


def bar_swing(bar: dict[str, Any], steps: int) -> float:
    ratio = bar.get("swing", 0.5)
    validate_meter_map({"swing": ratio}, steps)
    return float(ratio)


def subdivision_phase(subdivision: int, steps: int, ratio: float) -> float:
    phase = subdivision / steps
    return 2 * ratio * phase if phase <= 0.5 else ratio + 2 * (1 - ratio) * (phase - 0.5)
