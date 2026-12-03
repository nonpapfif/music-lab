"""Distribute independently moving notes of one guitar source across idle guitars."""

from collections import defaultdict
from itertools import pairwise

from acoustic.difficulty import assess_difficulty
from arrangement.domain import Cells, InstrumentSetup, Performer, Record
from arrangement.playability import fretting_fingers, source_family, source_name
from arrangement.score.clock import ScoreClock


def boundary_holds(row: Record, following: Record | None) -> list[set[int]]:
    """Leave complete note events that enter or leave the bar with their original performer."""
    held = row["continuations"]
    pinned: list[set[int]] = [set() for _ in held]
    if not held:
        return pinned
    for pitch in held[0]:
        pinned[0].add(pitch)
        for i in range(1, len(held)):
            if pitch not in held[i]:
                break
            pinned[i].add(pitch)
    if following and following["source_instrument"] == row["source_instrument"]:
        for pitch in following["continuations"][0]:
            for i in range(len(held) - 1, -1, -1):
                if pitch not in row["cells"][i]:
                    break
                pinned[i].add(pitch)
                if pitch not in held[i]:
                    break
    return pinned


def voice(
    row: Record, pitches: Cells, player: str, setup: InstrumentSetup | None, clock: ScoreClock
) -> Record | None:
    level = setup.level if setup else row["player_level"]
    holds = []
    technique = []
    for i, notes in enumerate(pitches):
        if setup and (
            len(notes) > setup.polyphony or any(not setup.low <= n <= setup.high for n in notes)
        ):
            return None
        fingers = [
            finger
            for n, finger in zip(row["cells"][i], row["technique"][i]["string_fret"])
            if n in notes
        ]
        if (
            setup
            and setup.max_fret < 24
            and (any(fret > setup.max_fret for _, fret in fingers) or fretting_fingers(fingers) > 4)
        ):
            return None
        frets = [f for _, f in fingers if f]
        if frets and max(frets) - min(frets) > (3 if level < 3 else 5):
            return None
        technique.append({"string_fret": fingers})
        holds.append([n for n in row["continuations"][i] if n in notes])
    lengths = clock.cell_lengths[row["bar"] - 1]
    times = [0.0]
    for length in lengths:
        times.append(times[-1] + length)
    difficulty, _ = assess_difficulty(
        pitches, holds, times[:-1], times[-1], times[: -1 : clock.steps], row["role"]
    )
    if difficulty > level:
        return None
    part = {**row, "cells": pitches, "continuations": holds, "technique": technique}
    if setup:
        part.update(
            player=player,
            owner=player,
            player_level=setup.level,
            equipment=setup.equipment,
            _setup_index=setup.index,
            processor=setup.processor,
            available_effects=sorted(setup.effects),
            available_players=sorted(set(row["available_players"]) | {player}),
        )
    return part


def independent_steps(row: Record, a: Cells, b: Cells, steps: int) -> int:
    """Distinguish rearticulating voices from together-struck chords and parallel power chords."""
    separate = 0
    overlapping = 0
    dyads: list[tuple[int, int]] = []
    positions = []
    for i, (first, second, holds) in enumerate(zip(a, b, row["continuations"])):
        if not first or not second:
            continue
        overlapping += 1
        left, right = set(first) - set(holds), set(second) - set(holds)
        if max(first) < min(second) or max(second) < min(first):
            dyad = min(min(first), min(second)), max(max(first), max(second))
            if not dyads or dyad != dyads[-1]:
                dyads.append(dyad)
                positions.append(i)
        if bool(left) != bool(right):
            separate += 1
    motion = 0
    if len(set(dyads)) >= 3 and positions[-1] - positions[0] >= steps:
        for (lo, hi), (next_lo, next_hi) in pairwise(dyads):
            lower, upper = next_lo - lo, next_hi - hi
            if (lower or upper) and lower * upper <= 0:
                motion += 1
    evidence = max(separate, motion)
    return evidence if overlapping >= 2 and evidence >= 2 else 0


def divide_guitar(
    row: Record,
    player: Performer,
    spare: InstrumentSetup,
    pinned: list[set[int]],
    clock: ScoreClock,
) -> tuple[Record, Record] | None:
    notes = row["cells"]
    thresholds = sorted({n for cell in notes for n in cell})[1:]
    best = (0, 0, 0)
    selected = None
    for threshold in thresholds:
        for move_upper in (True, False):
            moved = [
                [n for n in cell if ((n >= threshold) == move_upper) and n not in lock]
                for cell, lock in zip(notes, pinned)
            ]
            stay = [[n for n in cell if n not in other] for cell, other in zip(notes, moved)]
            independent = independent_steps(row, stay, moved, clock.steps)
            if not independent:
                continue
            # Reject a chord with staggered releases or noise followed by an isolated attack.
            attacks = [
                sum(bool(set(cell) - set(held)) for cell, held in zip(lane, row["continuations"]))
                for lane in (stay, moved)
            ]
            if min(attacks) == 0 and not any(row["continuations"][0]):
                continue
            if max(attacks) < 2:
                continue
            rank = (independent, min(attacks), sum(map(len, moved)))
            if rank <= best:
                continue
            first = voice(row, stay, row["player"], None, clock)
            second = voice(row, moved, player.name, spare, clock)
            if first is None or second is None:
                continue
            for part, register in (
                (first, "lower" if move_upper else "upper"),
                (second, "upper" if move_upper else "lower"),
            ):
                part["arranged_voice"] = register
                part["reason"] = (
                    f"Live {register} voicing of one guitar source shared by two players."
                )
            selected, best = (first, second), rank
    return selected


def split_guitar_voices(
    source: Record, roster: list[Performer], rows: list[Record]
) -> list[Record]:
    guitars = [p for p in roster if any(s.instrument == "guitar" for s in p.setups)]
    if len(guitars) < 2:
        return rows
    guitar_tracks = {
        p["instrument"] for p in source["phrases"] if source_family(p.get("instrument")) == "guitar"
    }
    if len(guitar_tracks) != 1 or source_name(next(iter(guitar_tracks))) not in {
        "guitar",
        "guitars",
        "electric guitar",
        "acoustic guitar",
    }:
        return rows
    count = max(len(source.get("timeline", [])), max(r["bar"] for r in rows))
    clock = ScoreClock.from_source(source, count)
    bookings = {(r["player"], r["bar"]): r for r in rows if r["status"] == "assigned"}
    gear = {(r["equipment"], r["bar"]) for r in bookings.values() if r.get("equipment")}
    grouped: dict[int, list[Record]] = defaultdict(list)
    for row in rows:
        if row["source_instrument"] in guitar_tracks:
            grouped[row["bar"]].append(row)
    result = []
    for row in rows:
        number, name = row["bar"], row["player"]
        if (
            row["instrument"] != "guitar"
            or row["source_instrument"] not in guitar_tracks
            or row["status"] != "assigned"
            or len(grouped[number]) != 1
            or sum(len(c) > 1 for c in row["cells"]) < 2
        ):
            result.append(row)
            continue
        pinned = boundary_holds(row, bookings.get((name, number + 1)))
        split = None
        for player in guitars:
            if (player.name, number) in bookings:
                continue
            if any(
                other and other["instrument"] != "guitar"
                for distance in range(1, player.switch_rest_bars + 1)
                for other in (
                    bookings.get((player.name, number - distance)),
                    bookings.get((player.name, number + distance)),
                )
            ):
                continue
            for setup in player.setups:
                if (
                    setup.instrument != "guitar"
                    or (setup.equipment, number) in gear
                    or not {row["role"], row["base_role"]} & setup.roles
                ):
                    continue
                split = divide_guitar(row, player, setup, pinned, clock)
                if split:
                    break
            if split:
                break
        result.extend(split if split else (row,))
    return result
