"""Arrange evidence-backed musical phrases for the available performers."""

import math
from dataclasses import dataclass
from typing import Any

from acoustic.meter_map import bar_meter

PROGRAM = {"guitar": 27, "keys": 0, "synth": 80, "bass": 33, "drums": 0, "vocals": 52}


Record = dict[str, Any]
Cells = list[list[int]]


def grid(source: Record) -> tuple[int, int]:
    return source.get("beats_per_bar", 4), source.get("steps_per_beat", 1)


def bar_size(source: Record, number: int) -> int:
    beats, steps = grid(source)
    timeline = source.get("timeline")
    if timeline and 1 <= number <= len(timeline):
        beats = bar_meter(timeline[number - 1], beats)
    return beats * steps


def valid_tempo(value: Any) -> bool:
    return type(value) in (float, int) and 4 <= value <= 300


def integer(value: object, low: int, high: int) -> bool:
    return type(value) is int and low <= value <= high


def label(value: object) -> bool:
    return (
        isinstance(value, str) and bool(value.strip()) and all(char.isprintable() for char in value)
    )


def records(document: Record, field: str) -> list[Record]:
    items = document.get(field)
    if not isinstance(items, list) or not items:
        raise ValueError(f"{field} must be a nonempty list")
    seen = set()
    for item in items:
        if not isinstance(item, dict) or not label(item.get("id")):
            raise ValueError(f"Each entry in {field} needs a printable, nonempty id")
        if item["id"] in seen:
            raise ValueError(f"Duplicate {field} id: {item['id']}")
        seen.add(item["id"])
    return items


def validate(source: Record, profile: Record) -> None:
    if not isinstance(source, dict) or not isinstance(profile, dict):
        raise TypeError("Source and profile must each be a JSON object")
    if not label(source.get("title")) or not valid_tempo(source.get("tempo")):
        raise ValueError("Expected a printable title and a tempo from 4 to 300")
    if not label(profile.get("name")):
        raise ValueError("Expected a printable profile name")
    beats, steps = grid(source)
    if not integer(beats, 1, 16) or type(steps) is not int or steps not in (1, 2, 4):
        raise ValueError("Expected 1-16 quarter beats per bar and 1, 2 or 4 steps per beat")
    if type(profile.get("cover_non_band", False)) is not bool:
        raise TypeError("cover_non_band must be true or false")
    if type(profile.get("share_keyboard_layers", False)) is not bool:
        raise TypeError("share_keyboard_layers must be true or false")
    players = records(profile, "players")
    if len(players) > 16:
        raise ValueError("Expected at most sixteen players")
    for player in players:
        validate_setup(player)
        singing = player.get("can_sing_backing", False)
        if type(singing) is not bool:
            raise TypeError(f"{player['id']}: can_sing_backing must be true or false")
        if singing:
            validate_setup(backing_setup(player))
        alternatives = player.get("alternates", [])
        if not isinstance(alternatives, list):
            raise TypeError(f"{player['id']}: alternates must be a list of instrument setups")
        for alternate in alternatives:
            if not isinstance(alternate, dict) or "instrument" not in alternate:
                raise ValueError(f"{player['id']}: alternate needs an instrument")
            validate_setup({**player, **alternate})
        if singing and "vocals" in [s["instrument"] for s in [player, *alternatives]]:
            raise ValueError(f"{player['id']}: simultaneous backing is for instrumental setups")
    for phrase in records(source, "phrases"):
        importance = phrase.get("importance", 1)
        if type(importance) not in (int, float) or not math.isfinite(importance) or importance < 0:
            raise ValueError(f"{phrase['id']}: importance must be a nonnegative finite number")
        if not isinstance(phrase.get("effects", []), (list, dict)):
            raise TypeError(f"{phrase['id']}: effects must be a list or an evidence object")
        phrase_id = phrase["id"]
        if type(phrase.get("bar")) is not int or phrase["bar"] < 1:
            raise ValueError(f"{phrase_id}: bar must be a positive integer")
        if not label(phrase.get("role")) or not integer(phrase.get("level"), 1, 5):
            raise ValueError(f"{phrase_id}: expected a role name and a skill level from 1 to 5")
        if type(phrase.get("required")) is not bool:
            raise ValueError(f"{phrase_id}: required must be true or false")
        if "cells" not in phrase:
            raise ValueError(f"{phrase_id}: cells must be provided, use null for missing evidence")
        cells = phrase["cells"]
        if cells is None:
            continue
        if not isinstance(cells, list) or len(cells) != bar_size(source, phrase["bar"]):
            raise ValueError(f"{phrase_id}: incorrect number of grid cells")
        for cell in cells:
            if (
                not isinstance(cell, list)
                or not all(integer(n, 12, 127) for n in cell)
                or len(set(cell)) != len(cell)
            ):
                raise ValueError(f"{phrase_id}: each cell needs distinct integer pitches 12-127")
        lyrics = phrase.get("lyrics")
        if lyrics is not None and (
            not isinstance(lyrics, list)
            or len(lyrics) != len(cells)
            or any(syllable is not None and not label(syllable) for syllable in lyrics)
        ):
            raise ValueError(f"{phrase_id}: lyrics must be one syllable or null per cell")
        fermatas = phrase.get("fermatas", [])
        if not isinstance(fermatas, list) or any(
            not integer(step, 0, len(cells) - 1) for step in fermatas
        ):
            raise ValueError(f"{phrase_id}: fermatas must list zero-based grid steps")
        held = phrase.get("continuations")
        if held is not None and (
            not isinstance(held, list)
            or len(held) != len(cells)
            or any(
                not isinstance(notes, list)
                or any(type(n) is not int or n not in cell for n in notes)
                for notes, cell in zip(held, cells)
            )
        ):
            raise ValueError(f"{phrase_id}: continuations must name sounding pitches at each step")


def validate_setup(player: Record) -> None:
    player_id = player["id"]
    limits = player.get("range")
    if not (
        isinstance(limits, list)
        and len(limits) == 2
        and all(integer(n, 12, 127) for n in limits)
        and limits[0] <= limits[1]
    ):
        raise ValueError(f"{player_id}: expected an ascending pitch range within 12-127")
    if type(player.get("simplify", False)) is not bool:
        raise ValueError(f"{player_id}: simplify must be true or false")
    roles = player.get("roles")
    if not isinstance(roles, list) or not roles or not all(label(role) for role in roles):
        raise ValueError(f"{player_id}: roles must be a nonempty list of names")
    if player.get("instrument") not in tuple(PROGRAM):
        raise ValueError(f"{player_id}: unknown instrument")
    if not integer(player.get("polyphony"), 1, 116) or not integer(player.get("level"), 1, 5):
        raise ValueError(f"{player_id}: expected polyphony 1-116 and skill level 1-5")
    if not integer(player.get("switch_rest_bars", 1), 0, 16):
        raise ValueError(f"{player_id}: switch_rest_bars must be 0-16")
    effects = player.get("available_effects", [])
    if not isinstance(effects, list) or not all(label(name) for name in effects):
        raise ValueError(f"{player_id}: available_effects must be a list of effect names")
    if "processor" in player and not label(player["processor"]):
        raise ValueError(f"{player_id}: processor must be a device name")
    if "equipment" in player and not label(player["equipment"]):
        raise ValueError(f"{player_id}: equipment must be a name")


@dataclass(frozen=True)
class InstrumentSetup:
    """One physical instrument available to a particular player."""

    instrument: str
    roles: frozenset[str]
    level: int
    low: int
    high: int
    polyphony: int
    equipment: str | None
    simplify: bool
    effects: frozenset[str]
    processor: str | None
    max_fret: int = 24
    # Unique within the performer: equipment denotes an optional shared resource, not a setup.
    index: int = 0
    max_key_span: int | None = None

    @classmethod
    def from_record(cls, data: Record, index: int = 0) -> "InstrumentSetup":
        low, high = data["range"]
        max_fret = (
            21
            if data["instrument"] == "guitar" and data.get("model") == "Fender Miyavi Telecaster"
            else 24
        )
        if max_fret < 24:
            high = min(high, 64 + max_fret)
        minifreak = data["instrument"] in {"keys", "synth"} and any(
            isinstance(value, str)
            and value.strip().casefold() in {"minifreak", "arturia minifreak"}
            for value in (data.get("model"), data.get("equipment"))
        )
        return cls(
            data["instrument"],
            frozenset(data["roles"]),
            data["level"],
            low,
            high,
            data["polyphony"],
            data.get("equipment"),
            data.get("simplify", False),
            frozenset(data.get("available_effects", [])),
            data.get("processor"),
            max_fret,
            index,
            36 if minifreak else None,
        )


@dataclass(frozen=True)
class Performer:
    name: str
    setups: tuple[InstrumentSetup, ...]
    switch_rest_bars: int

    @classmethod
    def from_record(cls, data: Record) -> "Performer":
        setups = tuple(
            InstrumentSetup.from_record({**data, **alt}, index)
            for index, alt in enumerate([{}, *data.get("alternates", [])])
        )
        return cls(data["id"], setups, data.get("switch_rest_bars", 1))


def keyboard_setup_candidates(
    setups: tuple[InstrumentSetup, ...], row: Record
) -> list[InstrumentSetup]:
    """Match the published setup descriptors without guessing from performed pitches."""
    return [
        setup
        for setup in setups
        if setup.instrument == row["instrument"]
        and setup.equipment == row.get("equipment")
        and setup.level == row.get("player_level")
        and setup.processor == row.get("processor")
        and setup.effects == frozenset(row.get("available_effects", []))
        and (row.get("setup_index") is None or setup.index == row["setup_index"])
    ]


def backing_setup(player: Record) -> Record:
    return {
        "id": f"{player['id']} (backing vocals)",
        "instrument": "vocals",
        "roles": ["backing"],
        "range": player.get("backing_range"),
        "level": player.get("backing_level"),
        "polyphony": 1,
        "owner": player["id"],
        "simplify": player.get("simplify", False),
        "can_sing_backing": False,
    }


def performing_parts(profile: Record) -> list[Record]:
    """Add a separate mouth resource only for a musician explicitly profiled for backing vocals."""
    players = list(profile["players"])
    names = {p["id"] for p in players}
    for player in profile["players"]:
        if player.get("can_sing_backing"):
            voice = backing_setup(player)
            while voice["id"] in names:
                voice["id"] += " (voice)"
            players.append(voice)
            names.add(voice["id"])
    return players
