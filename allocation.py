"""Roster allocation policy and realization of performer tracks."""

from collections.abc import Iterator
from dataclasses import dataclass, field, replace

from arrangement_domain import Cells, Performer, Record, grid, performing_parts, validate
from playability import Choice, maintain_holds, realize

Resource = tuple[str, str]
Score = tuple[int, float, int]
Assignment = tuple[Score, list[Choice | None]]


@dataclass
class EnsembleState:
    last_played: dict[str, tuple[int, str]] = field(default_factory=dict)
    role_owner: dict[str, str] = field(default_factory=dict)

    def candidates(self, phrase: Record, roster: list[Performer], steps: int) -> list[Choice]:
        if not phrase["cells"] or not any(phrase["cells"]):
            return []
        options: list[Choice] = []
        for player in roster:
            prior = self.last_played.get(player.name)
            for setup in player.setups:
                if (
                    prior
                    and prior[1] != setup.instrument
                    and phrase["bar"] - prior[0] - 1 < player.switch_rest_bars
                ):
                    continue
                option = realize(phrase, player, setup, steps)
                if option:
                    if self.role_owner.get(phrase["role"]) == player.name:
                        option = replace(option, quality=option.quality + 2)
                    options.append(option)
        return options

    def remember(self, phrase: Record, choice: Choice) -> None:
        self.last_played[choice.player] = (phrase["bar"], choice.setup.instrument)
        self.role_owner[phrase["role"]] = choice.player


def select_bar(phrases: list[Record], options: list[list[Choice]]) -> list[Choice | None]:
    """Optimize required coverage, importance and realization quality within a single bar."""
    states: dict[frozenset[Resource], Assignment] = {frozenset(): ((0, 0, 0), [])}
    for phrase, candidates in zip(phrases, options):
        next_states: dict[frozenset[Resource], Assignment] = {}
        for used, (score, selections) in states.items():
            for candidate in [*candidates, None]:
                resources: set[Resource] = set()
                value = score
                if candidate:
                    resources.add(("player", candidate.player))
                    if candidate.setup.equipment:
                        resources.add(("equipment", candidate.setup.equipment))
                    if resources & used:
                        continue
                    value = (
                        score[0] + int(phrase["required"]),
                        score[1] + 1 + phrase.get("importance", 1),
                        score[2] + candidate.quality,
                    )
                taken = used | resources
                if taken not in next_states or value > next_states[taken][0]:
                    next_states[taken] = value, [*selections, candidate]
        states = next_states
    return max(states.values(), key=lambda pair: pair[0])[1]


def decision(phrase: Record, choice: Choice | None, options: list[Choice]) -> Record:
    cells = phrase["cells"]
    bar = phrase["bar"]
    if choice:
        status, reason = (
            "assigned",
            "Playable assignment selected by required coverage, importance and fidelity.",
        )
    elif cells is None:
        status, reason = "missing_evidence", "No pitches established for this phrase."
    elif not any(cells) and "unknown" in (phrase.get("cell_states") or []):
        status, reason = "missing_evidence", "No reliable pitches in active source cells."
    elif not any(cells):
        status, reason = "source_rest", "Source contains explicit rests."
    elif options:
        status, reason = (
            "player_busy",
            "A competing phrase, shared device or instrument change uses the available setup.",
        )
    else:
        status, reason = (
            "no_capable_player",
            "No playable setup within role, skill, range and switch limits.",
        )
    return {
        "phrase": phrase["id"],
        "bar": bar,
        "role": phrase["role"],
        "required": phrase["required"],
        "status": status,
        "source_cells": cells,
        "equipment": choice.setup.equipment if choice else None,
        "available_effects": sorted(choice.setup.effects) if choice else [],
        "processor": choice.setup.processor if choice else None,
        "player_level": choice.setup.level if choice else None,
        "source_instrument": phrase.get("instrument"),
        "continuations": choice.continuations if choice else [],
        "base_role": phrase.get("base_role", phrase["role"]),
        "cells": choice.cells if choice else cells,
        "player": choice.player if choice else None,
        "instrument": choice.setup.instrument if choice else None,
        "changes": choice.changes if choice else [],
        "technique": choice.technique if choice else [],
        "confidence": phrase.get("confidence"),
        "evidence": phrase.get("evidence"),
        "cell_states": phrase.get("cell_states"),
        "reason": reason,
        "available_players": [c.player for c in options],
        "effects": phrase.get("effects", []),
    }


def arrange(source: Record, profile: Record) -> list[Record]:
    validate(source, profile)
    if source.get("timeline"):
        from score_clock import ScoreClock

        clock = ScoreClock.from_source(source, len(source["timeline"]))
        for phrase in source["phrases"]:
            bar = phrase["bar"]
            if bar > len(clock.cell_lengths):
                raise ValueError(f"{phrase['id']}: bar lies beyond the recorded timeline")
            if phrase["cells"] and any(phrase["cells"][len(clock.cell_lengths[bar - 1]) :]):
                raise ValueError(f"{phrase['id']}: pitches extend beyond the recorded bar")
    _, steps = grid(source)
    performers = performing_parts(profile)
    roster = [Performer.from_record(item) for item in performers]
    by_bar: dict[int, list[Record]] = {}
    for phrase in source["phrases"]:
        by_bar.setdefault(phrase["bar"], []).append(phrase)
    state = EnsembleState()
    decisions = []
    if any(len(p.setups) > 1 for p in roster):
        from song_schedule import schedule

        timeline = [p for _, group in sorted(by_bar.items()) for p in group]
        all_options = [state.candidates(p, roster, steps) for p in timeline]
        selections = schedule(timeline, all_options, roster)
        for phrase, selection, candidates in zip(timeline, selections, all_options):
            decisions.append(decision(phrase, selection, candidates))
    else:
        for _, phrases in sorted(by_bar.items()):
            options = [state.candidates(phrase, roster, steps) for phrase in phrases]
            for phrase, choice, candidates in zip(phrases, select_bar(phrases, options), options):
                decisions.append(decision(phrase, choice, candidates))
                if choice:
                    state.remember(phrase, choice)
    owners = {item["id"]: item.get("owner", item["id"]) for item in performers}
    for row in decisions:
        row["owner"] = owners.get(row["player"])
    maintain_holds(decisions)
    return decisions


def parts(
    source: Record, profile: Record, decisions: list[Record]
) -> Iterator[tuple[Record, list[Cells]]]:
    beats, steps = grid(source)
    count = max(max(p["bar"] for p in source["phrases"]), len(source.get("timeline", [])))
    by_player = {(r["player"], r["bar"]): r for r in decisions if r["status"] == "assigned"}
    for player in performing_parts(profile):
        bars = []
        for bar in range(1, count + 1):
            row = by_player.get((player["id"], bar))
            bars.append(row["cells"] if row else [[] for _ in range(beats * steps)])
        yield player, bars
