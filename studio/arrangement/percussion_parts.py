"""Share one drum kit between compatible source percussion lines."""

from collections import defaultdict
from dataclasses import replace

from arrangement.domain import Cells, Record
from arrangement.playability import Choice, drum_limbs_fit, source_name


def share_percussion(
    phrases: list[Record], choices: list[Choice | None], options: list[list[Choice]]
) -> dict[str, list[str]]:
    """Add available hits to the chosen drummer's existing part without occupying another setup."""
    by_bar: dict[int, list[int]] = defaultdict(list)
    for i, phrase in enumerate(phrases):
        if phrase.get("base_role", phrase["role"]) in {"drums", "percussion"}:
            by_bar[phrase["bar"]].append(i)
    shared: dict[str, list[str]] = {}
    for group in by_bar.values():
        lead = next((i for i in group if choices[i] is not None), None)
        if lead is None:
            continue
        base = choices[lead]
        assert base is not None
        occupied = [set(cell) for cell in base.cells]
        names = {source_name(phrases[lead].get("instrument") or phrases[lead]["role"])}
        members = [phrases[lead]["id"]]
        pending = sorted(
            (i for i in group if choices[i] is None),
            key=lambda i: (phrases[i]["required"], phrases[i].get("importance", 1)),
            reverse=True,
        )
        for i in pending:
            sound = source_name(phrases[i].get("instrument") or phrases[i]["role"])
            choice = next(
                (c for c in options[i] if c.player == base.player and c.setup == base.setup), None
            )
            if not choice or sound in names:
                continue
            cells: Cells = []
            proposed = [set(notes) for notes in occupied]
            for notes, used in zip(choice.cells, proposed):
                kept = []
                for note in sorted(notes, key=lambda n: (n not in {35, 36, 38, 40}, n)):
                    combined = used | {note}
                    if len(combined) <= base.setup.polyphony and drum_limbs_fit(combined):
                        kept.append(note)
                        used.add(note)
                cells.append(kept)
            if not any(cells):
                continue
            missing = sum(map(len, choice.cells)) - sum(map(len, cells))
            if missing and not choice.setup.simplify:
                continue
            occupied = proposed
            changes = list(choice.changes)
            if missing:
                changes.append(f"{missing} percussion hits omitted at simultaneous-play limits")
            holds = [
                [n for n in held if n in cell] for held, cell in zip(choice.continuations, cells)
            ]
            choices[i] = replace(choice, cells=cells, continuations=holds, changes=changes)
            names.add(sound)
            members.append(phrases[i]["id"])
        if len(members) > 1:
            for phrase_id in members:
                shared[phrase_id] = members
    return shared


def performed_bars(decisions: list[Record]) -> dict[tuple[str, int], Record]:
    """Return each physical staff's realized cells while retaining the separate source ledger."""
    by_part: dict[tuple[str, int], Record] = {}
    for row in decisions:
        if row["status"] != "assigned":
            continue
        key = row["player"], row["bar"]
        if row.get("cover_performance"):
            by_part[key] = {**row, **row["cover_performance"]}
            continue
        if row.get("layer_performance"):
            by_part[key] = {**row, **row["layer_performance"]}
            continue
        if row.get("shared_cover") or row.get("shared_layers"):
            continue
        if key not in by_part or not row.get("shared_percussion"):
            by_part[key] = row
            continue
        prior = by_part[key]
        cells = [sorted(set(a) | set(b)) for a, b in zip(prior["cells"], row["cells"])]
        holds = [
            sorted(set(cell) - (set(a) - set(ah)) - (set(b) - set(bh)))
            for cell, a, ah, b, bh in zip(
                cells, prior["cells"], prior["continuations"], row["cells"], row["continuations"]
            )
        ]
        by_part[key] = {**prior, "cells": cells, "continuations": holds}
    return by_part
