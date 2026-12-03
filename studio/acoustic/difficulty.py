"""Estimate phrase difficulty from measured attack timing and sounding pitches."""

from itertools import pairwise


def attack_density_level(attacks: int, rate: float) -> int:
    return 1 + sum(rate > limit for limit in (3.0, 5.0, 7.0, 10.0)) if attacks >= 3 else 1


def assess_difficulty(
    cells: list[list[int]],
    holds: list[list[int]],
    times: list[float],
    end: float,
    beats: list[float],
    role: str,
) -> tuple[int, dict[str, float | int]]:
    attacks = [
        (t, min(pitches))
        for t, cell, held in zip(times, cells, holds)
        if (pitches := [n for n in cell if n not in held])
    ]
    rate = len(attacks) / max(0.001, end - times[0]) if times else 0.0
    motion = (
        [(abs(b[1] - a[1]), b[0] - a[0]) for a, b in pairwise(attacks)] if role != "drums" else []
    )
    shifts = sum(distance >= 7 and delta <= 0.40 for distance, delta in motion)
    offbeats = sum(all(abs(t - beat) > 0.015 for beat in beats) for t, _ in attacks)
    width = max((len(c) for c in cells), default=0)
    density_level = attack_density_level(len(attacks), rate)
    level = max(1, min(5, width), density_level)
    if shifts >= 2:
        level = min(5, level + 1)
    if len(attacks) >= 3 and offbeats * 2 > len(attacks) and rate > 2:
        level = min(5, level + 1)
    return level, {
        "attacks": len(attacks),
        "attacks_per_second": round(rate, 3),
        "polyphony": width,
        "quick_register_shifts": shifts,
        "largest_pitch_jump": max((a for a, _ in motion), default=0),
        "offbeat_attacks": offbeats,
    }
