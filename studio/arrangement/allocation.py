"""Roster allocation policy and realization of performer tracks."""

from collections.abc import Iterator
from dataclasses import dataclass, field, replace

from arrangement.bass_fingering import assign_bass_positions
from arrangement.domain import (
    Cells,
    Performer,
    Record,
    bar_size,
    grid,
    keyboard_setup_candidates,
    performing_parts,
    validate,
)
from arrangement.guitar_fingering import assign_guitar_positions
from arrangement.guitar_voicing import split_guitar_voices
from arrangement.keyboard_layers import layer_options, refit_keyboard_rows, share_keyboard_layers
from arrangement.nonband_cover import (
    additional_source,
    cover_sources,
    enforce_live_frets,
    shape_for,
)
from arrangement.percussion_parts import performed_bars, share_percussion
from arrangement.playability import (
    Choice,
    allocation_family,
    allocation_name,
    drop_bass_doubling,
    maintain_holds,
    realize,
    sings_lead,
    source_family,
    tidy_shapes,
)

Resource = tuple[str, str]
Score = tuple[int, int, float, int]
Assignment = tuple[Score, list[Choice | None]]


@dataclass
class EnsembleState:
    last_played: dict[str, tuple[int, str]] = field(default_factory=dict)
    role_owner: dict[str, str] = field(default_factory=dict)

    def candidates(
        self,
        phrase: Record,
        roster: list[Performer],
        steps: int,
        rests: dict[str, set[int]],
        *,
        share_layers: bool = False,
    ) -> list[Choice]:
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
                # A residual accompaniment may contain synth/strings even when the piano rests.
                residual_keys = allocation_family(
                    phrase.get("instrument"), share_layers
                ) == "other" and setup.instrument in {
                    "keys",
                    "synth",
                }
                silence = set() if residual_keys else rests.get(setup.instrument, set())
                if (
                    allocation_name(player.name, share_layers) != setup.instrument
                    and allocation_family(player.name, share_layers) == setup.instrument
                ):
                    silence = silence | rests.get(allocation_name(player.name, share_layers), set())
                option = realize(phrase, player, setup, steps, silence, share_layers=share_layers)
                if option:
                    if self.role_owner.get(phrase["role"]) == player.name:
                        option = replace(option, quality=option.quality + 2)
                    options.append(option)
        return options

    def remember(self, phrase: Record, choice: Choice) -> None:
        self.last_played[choice.player] = (phrase["bar"], choice.setup.instrument)
        self.role_owner[phrase["role"]] = choice.player


def source_rests(phrases: list[Record], *, share_layers: bool = False) -> dict[str, set[int]]:
    """Protect cells where every available source for an instrument specifies a rest."""
    rests: dict[str, set[int]] = {}
    for phrase in phrases:
        family = allocation_family(phrase.get("instrument"), share_layers)
        if not family:
            continue
        cells = phrase["cells"] or []
        states = phrase.get("cell_states") or ["rest" if not c else "pitched" for c in cells]
        silent = {
            i for i, (cell, state) in enumerate(zip(cells, states)) if not cell and state == "rest"
        }
        # Withhold substitutions when separation could not attribute audible
        # material. Its source status stays unknown in the decision ledger.
        silent.update(phrase.get("unattributed_steps", []))
        for key in {family, allocation_name(phrase["instrument"], share_layers)}:
            rests[key] = rests.get(key, silent) & silent
    return rests


def select_bar(phrases: list[Record], options: list[list[Choice]]) -> list[Choice | None]:
    """Optimize required coverage, importance and realization quality within a single bar."""
    states: dict[frozenset[Resource], Assignment] = {frozenset(): ((0, 0, 0, 0), [])}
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
                        score[1] + int(sings_lead(phrase, candidate)),
                        score[2] + 1 + phrase.get("importance", 1),
                        score[3] + candidate.quality,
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
    elif (
        phrase.get("base_role", phrase["role"]) == "backing"
        and source_family(phrase.get("instrument")) == "vocals"
    ):
        status = "player_busy" if options else "no_capable_player"
        reason = "No free vocal setup can sing this backing line within its declared limits."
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
        "_setup_index": choice.setup.index if choice else None,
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
        from arrangement.score.clock import ScoreClock

        clock = ScoreClock.from_source(source, len(source["timeline"]))
        for phrase in source["phrases"]:
            bar = phrase["bar"]
            if bar > len(clock.cell_lengths):
                raise ValueError(f"{phrase['id']}: bar lies beyond the recorded timeline")
            if any(step >= len(clock.cell_lengths[bar - 1]) for step in phrase.get("fermatas", [])):
                raise ValueError(f"{phrase['id']}: fermata lies beyond the recorded bar")
            if phrase["cells"] and any(phrase["cells"][len(clock.cell_lengths[bar - 1]) :]):
                raise ValueError(f"{phrase['id']}: pitches extend beyond the recorded bar")
    _, steps = grid(source)
    performers = performing_parts(profile)
    roster = [Performer.from_record(item) for item in performers]
    by_bar: dict[int, list[Record]] = {}
    for phrase in source["phrases"]:
        by_bar.setdefault(phrase["bar"], []).append(phrase)
    share_layers = profile.get("share_keyboard_layers", False)
    rests = {bar: source_rests(group, share_layers=share_layers) for bar, group in by_bar.items()}
    state = EnsembleState()
    cover = profile.get("cover_non_band", False)
    lead_singers = {
        player.name
        for player in roster
        if any(
            setup.instrument == "vocals" and setup.roles & {"melody", "hook"}
            for setup in player.setups
        )
    }

    def options_for(phrase: Record) -> list[Choice]:
        if cover and additional_source(phrase, share_layers=share_layers):
            if source_family(phrase.get("instrument")) != "vocals":
                return []
            return [
                c
                for c in state.candidates(
                    phrase, roster, steps, rests[phrase["bar"]], share_layers=share_layers
                )
                if c.setup.instrument == "vocals" and c.player not in lead_singers
            ]
        options = state.candidates(
            phrase, roster, steps, rests[phrase["bar"]], share_layers=share_layers
        )
        return [
            c
            for c in options
            if c.setup.instrument != "guitar"
            or not (cover or c.setup.max_fret < 24)
            or c.setup.simplify
            or all(shape_for(cell, c.setup, {}) is not None for cell in c.cells)
        ]

    decisions = []
    one_drummer = sum(any(s.instrument == "drums" for s in p.setups) for p in roster) == 1
    shared: dict[str, list[str]] = {}
    layer_candidates: dict[str, list[Choice]] = {}
    if any(len(p.setups) > 1 for p in roster):
        from arrangement.song_schedule import schedule

        timeline = [p for _, group in sorted(by_bar.items()) for p in group]
        all_options = [options_for(p) for p in timeline]
        layers = []
        if share_layers:
            from arrangement.score.clock import ScoreClock

            count = max(max(p["bar"] for p in timeline), len(source.get("timeline", [])))
            layers = layer_options(timeline, all_options, ScoreClock.from_source(source, count))
            layer_candidates.update((p["id"], c) for p, c in zip(timeline, all_options))
        selections = schedule(timeline, all_options, roster, layers)
        if one_drummer:
            shared = share_percussion(timeline, selections, all_options)
        for phrase, selection, candidates in zip(timeline, selections, all_options):
            decisions.append(decision(phrase, selection, candidates))
    else:
        for _, phrases in sorted(by_bar.items()):
            options = [options_for(phrase) for phrase in phrases]
            if share_layers:
                layer_candidates.update((p["id"], c) for p, c in zip(phrases, options))
            selected = select_bar(phrases, options)
            if one_drummer:
                shared.update(share_percussion(phrases, selected, options))
            for phrase, choice, candidates in zip(phrases, selected, options):
                decisions.append(decision(phrase, choice, candidates))
                if choice:
                    state.remember(phrase, choice)
    owners = {item["id"]: item.get("owner", item["id"]) for item in performers}
    for row in decisions:
        row["owner"] = owners.get(row["player"])
        if row["phrase"] in shared:
            row["shared_percussion"] = shared[row["phrase"]]
            row["reason"] = "Combined with source percussion on one playable drum staff."
    maintain_holds(decisions)
    decisions = split_guitar_voices(source, roster, decisions)
    enforce_live_frets(roster, decisions, cover)
    if cover:
        cover_sources(source, roster, decisions, share_layers=share_layers)
    if share_layers:
        # Non-band cover keeps its capacity before the optional core layer pass.
        refit_keyboard_rows(source, roster, decisions)
        share_keyboard_layers(source, roster, decisions, layer_candidates)
    assign_guitar_positions(source, roster, decisions)
    assign_bass_positions(source, roster, decisions)
    drop_bass_doubling(decisions)
    tidy_shapes(decisions, {(p.name, s.index): s for p in roster for s in p.setups})
    # Preserve identity only when legacy descriptors cannot distinguish physical keyboard limits.
    setups = {player.name: player.setups for player in roster}
    for row in decisions:
        setup_index = row.pop("_setup_index")
        if row["status"] == "assigned" and row["instrument"] in {"keys", "synth"}:
            matching = keyboard_setup_candidates(setups[row["player"]], row)
            limits = {(s.low, s.high, s.polyphony, s.max_key_span) for s in matching}
            if len(limits) > 1 and any(s.max_key_span is not None for s in matching):
                row["setup_index"] = setup_index
    return decisions


def parts(
    source: Record, profile: Record, decisions: list[Record]
) -> Iterator[tuple[Record, list[Cells]]]:
    count = max(max(p["bar"] for p in source["phrases"]), len(source.get("timeline", [])))
    by_player = performed_bars(decisions)
    for player in performing_parts(profile):
        bars = []
        for bar in range(1, count + 1):
            row = by_player.get((player["id"], bar))
            bars.append(row["cells"] if row else [[] for _ in range(bar_size(source, bar))])
        yield player, bars
