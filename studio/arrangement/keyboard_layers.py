"""Opt-in sharing of simultaneous core keyboard, synth and guitar layers."""

from copy import deepcopy

from arrangement.domain import InstrumentSetup, Performer, Record
from arrangement.nonband_cover import Realization, note_events, reduce_into
from arrangement.playability import Choice, measured_attack_rate_fits, transcription_family
from arrangement.score.clock import ScoreClock

KEYBOARD = {"keys", "synth"}
LAYERED = KEYBOARD | {"guitar"}
UNPLACED = {"player_busy", "no_capable_player"}


def layer_family(phrase: Record) -> str | None:
    """Core source family that may join another part's staff (identity is unchanged)."""
    family = transcription_family(phrase.get("instrument"))
    return family if family in LAYERED else None


def layer_allowed(phrase: Record, setup: InstrumentSetup, anchor: Record | None) -> bool:
    """A keys setup splits or layers any part; a synth patch layers only synth sources."""
    return setup.instrument in KEYBOARD and not (
        setup.instrument == "synth"
        and (layer_family(phrase) != "synth" or (anchor and layer_family(anchor) != "synth"))
    )


def admit_choice(choice: Choice, occupied: Record | None, duration: float) -> Realization | None:
    """Use only pitches, attacks and holds admitted by ordinary setup realization."""
    events = note_events({"cells": choice.cells, "continuations": choice.continuations})
    result = reduce_into(events, choice.setup, occupied, len(choice.cells), duration)
    if result:
        result.changes = sorted(set(result.changes) | set(choice.changes))
    return result


def layer_options(
    phrases: list[Record], options: list[list[Choice]], clock: ScoreClock
) -> list[tuple[int, Choice, Choice]]:
    """Physically playable second layers on each keyboard host candidate in the same bar.

    Each entry is (phrase index, host choice, layer choice). The whole-song schedule may
    count a layer only when it also selects the host.
    """
    by_bar: dict[int, list[int]] = {}
    for i, phrase in enumerate(phrases):
        if layer_family(phrase) and any(phrase["cells"] or []):
            by_bar.setdefault(phrase["bar"], []).append(i)
    layers = []
    for bar, members in by_bar.items():
        duration = sum(clock.cell_lengths[bar - 1])
        for p in members:
            phrase = phrases[p]
            for q in members:
                if q == p:
                    continue
                for host in options[q]:
                    if not layer_allowed(phrase, host.setup, phrases[q]):
                        continue
                    choice = next(
                        (
                            c
                            for c in options[p]
                            if c.player == host.player and c.setup.index == host.setup.index
                        ),
                        None,
                    )
                    if choice is None:
                        continue
                    staff = {
                        "cells": host.cells,
                        "continuations": host.continuations,
                        "technique": host.technique,
                    }
                    result = admit_choice(choice, staff, duration)
                    if not result:
                        continue
                    changes = sorted({*result.changes, "layered on one keyboard staff"})
                    native = layer_family(phrase) == host.setup.instrument
                    layer = Choice(
                        host.player,
                        host.setup,
                        result.cells,
                        result.shapes,
                        changes,
                        5 * native - 3 * len(changes),
                        result.holds,
                    )
                    layers.append((p, host, layer))
    return layers


def staff(row: Record) -> Record:
    """The physical cells a player already performs in this bar."""
    return row.get("cover_performance") or row.get("layer_performance") or row


def share_keyboard_layers(
    source: Record,
    roster: list[Performer],
    rows: list[Record],
    candidates: dict[str, list[Choice]],
) -> None:
    """Admit unplaced core keyboard, synth or guitar phrases as declared layers.

    A keys setup is one stage keyboard that may split or layer patches. A synth setup holds
    one patch, so it takes only further synth-family layers. A guitar setup may take a part
    that its fingering admits. Every admitted attack keeps its own source line in the ledger;
    no pitch class is added beyond the source.
    """
    phrases = {p["id"]: p for p in source["phrases"]}
    count = max(max(p["bar"] for p in phrases.values()), len(source.get("timeline", [])))
    clock = ScoreClock.from_source(source, count)
    bookings: dict[tuple[str, int], Record] = {}
    for row in rows:
        if row["status"] == "assigned" and not (
            (row.get("shared_cover") and not row.get("cover_performance"))
            or (row.get("shared_layers") and not row.get("layer_performance"))
        ):
            bookings.setdefault((row["player"], row["bar"]), row)
    gear = {(r["equipment"], r["bar"]) for r in bookings.values() if r.get("equipment")}
    pending = [
        (row, phrases[row["phrase"]])
        for row in rows
        if row["status"] in UNPLACED
        and layer_family(phrases[row["phrase"]])
        and any(phrases[row["phrase"]]["cells"] or [])
    ]
    pending.sort(
        key=lambda item: (
            item[0]["bar"],
            not item[1]["required"],
            -item[1].get("importance", 1),
            -sum(map(len, item[1]["cells"])),
        )
    )
    for row, phrase in pending:
        bar = row["bar"]
        family = layer_family(phrase)
        duration = sum(clock.cell_lengths[bar - 1])
        options = {(c.player, c.setup.index): c for c in candidates[phrase["id"]]}
        best = None
        rank: tuple[int, ...] = (-1,)
        for player in roster:
            occupied = bookings.get((player.name, bar))
            anchor = phrases[occupied["phrase"]] if occupied else None
            for setup in player.setups:
                choice = options.get((player.name, setup.index))
                if choice is None:
                    continue
                if not (layer_allowed(phrase, setup, anchor) or setup.instrument == "guitar"):
                    continue
                if occupied:
                    if occupied["_setup_index"] != setup.index:
                        continue
                elif setup.equipment and (setup.equipment, bar) in gear:
                    continue
                if any(
                    other and other["instrument"] != setup.instrument
                    for distance in range(1, player.switch_rest_bars + 1)
                    for other in (
                        bookings.get((player.name, bar - distance)),
                        bookings.get((player.name, bar + distance)),
                    )
                ):
                    continue
                result = admit_choice(choice, staff(occupied) if occupied else None, duration)
                if not result:
                    continue
                value = (
                    result.melody,
                    result.matched,
                    int(setup.instrument == family),
                    int(occupied is None),
                )
                if value > rank:
                    rank = value
                    best = player, setup, occupied, result
        if best is None:
            continue
        player, setup, occupied, result = best
        changes = list(result.changes)
        if result.carried:
            changes.append("held note rearticulated on entering the shared part")
        if occupied:
            changes.append(f"layered on one {setup.instrument} staff")
        row.update(
            status="assigned",
            player=player.name,
            instrument=setup.instrument,
            equipment=setup.equipment,
            _setup_index=setup.index,
            available_effects=sorted(setup.effects),
            processor=setup.processor,
            player_level=setup.level,
            cells=result.cells,
            continuations=result.holds,
            technique=result.shapes,
            owner=player.name,
            changes=sorted(set(changes)),
            reason="Core part layered on one playable staff; its source stays attributed.",
        )
        if occupied:
            members = occupied.setdefault("shared_layers", [occupied["phrase"]])
            members.append(row["phrase"])
            row["shared_layers"] = members
            combined = {k: result.physical[k] for k in ("cells", "continuations", "technique")}
            occupied["layer_performance"] = combined
            if occupied.get("cover_performance"):
                occupied["cover_performance"] = deepcopy(combined)
        else:
            bookings[player.name, bar] = row
            if setup.equipment:
                gear.add((setup.equipment, bar))


def attack_classes(cells: list[list[int]], holds: list[list[int]]) -> set[tuple[int, int]]:
    return {(i, n % 12) for i, (c, h) in enumerate(zip(cells, holds)) for n in set(c) - set(h)}


def refit_keyboard_rows(source: Record, roster: list[Performer], rows: list[Record]) -> None:
    """Re-admit a solo keyboard row by whole note spans when that keeps more source attacks.

    The same physical limits apply as for layers: range, polyphony, two hands within the
    player's span and the player's attack density. Shared staves are left unchanged.
    """
    phrases = {p["id"]: p for p in source["phrases"]}
    count = max(max(p["bar"] for p in phrases.values()), len(source.get("timeline", [])))
    clock = ScoreClock.from_source(source, count)
    setups = {(p.name, s.index): s for p in roster for s in p.setups}
    for row in rows:
        phrase = phrases[row["phrase"]]
        if (
            row["status"] != "assigned"
            or row["instrument"] not in KEYBOARD
            or transcription_family(phrase.get("instrument")) not in KEYBOARD
            or row.get("shared_layers")
            or row.get("shared_cover")
            or row.get("shared_percussion")
            or row.get("cover_sound")
            or "source instrument rest preserved" in row["changes"]
        ):
            continue
        setup = setups[row["player"], row["_setup_index"]]
        if (
            phrase["level"] > setup.level
            or phrase.get("musician_edited_steps")
            or (
                isinstance(phrase.get("difficulty_evidence"), dict)
                and not measured_attack_rate_fits(phrase, setup)
            )
        ):
            # Never undo primary skill reductions, including on legacy inputs without evidence.
            continue
        size = len(phrase["cells"])
        result = reduce_into(
            note_events(phrase), setup, None, size, sum(clock.cell_lengths[row["bar"] - 1])
        )
        if not result:
            continue
        held = phrase.get("continuations") or [[]] * size
        source_attacks = attack_classes(phrase["cells"], held)
        old = attack_classes(row["cells"], row["continuations"] or [[]] * size)
        new = attack_classes(result.cells, result.holds)
        if len(new & source_attacks) <= len(old & source_attacks):
            continue
        changes = {"octave displacement" if "octave" in c else c for c in result.changes}
        row.update(
            cells=result.cells,
            continuations=result.holds,
            technique=result.shapes,
            changes=sorted(changes | {"keyboard part admitted by whole note spans"}),
        )
