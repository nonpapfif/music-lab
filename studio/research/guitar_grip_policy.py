"""Experimental comfort refinement of admitted guitar parts; no default caller."""

from copy import deepcopy
from dataclasses import dataclass
from itertools import groupby, pairwise

from arrangement.domain import InstrumentSetup, Performer, Record, performing_parts
from arrangement.guitar_fingering import (
    Cell,
    Shape,
    Weights,
    evidence_at,
    local_cost,
    position,
    shapes,
    shared_staff,
    width,
)
from arrangement.percussion_parts import performed_bars
from arrangement.playability import source_family
from arrangement.score.clock import ScoreClock


def stretch_mm(shape: Shape) -> float:
    frets = [f for _, f in shape if f > 0]
    if not frets:
        return 0.0
    return 648 * (2 ** (-min(frets) / 12) - 2 ** (-max(frets) / 12))


def power_family(notes: tuple[int, ...]) -> bool:
    """Only root/fifth and octave voicings, not arbitrary distorted harmonies."""
    return len(notes) >= 2 and {(n - min(notes)) % 12 for n in notes} <= {0, 7}


def rhythm_proxy(row: Record) -> bool:
    """Dense native rhythm is a proxy, not a measured distortion label."""
    if row.get("base_role") != "pulse" or source_family(row.get("source_instrument")) != "guitar":
        return False
    active = [c for c in row["cells"] if c]
    return bool(active) and 2 * sum(len(c) >= 2 for c in active) >= len(active)


@dataclass(frozen=True)
class State:
    notes: tuple[int, ...]
    shape: Shape


@dataclass
class Grip:
    cell: Cell
    cap: int
    span: int
    rhythm: bool
    simplify: bool
    row: Record
    step: int

    @property
    def original(self) -> State:
        return State(self.cell.notes, self.cell.baseline)


def compatible(prior: State, state: State, held: tuple[int, ...]) -> bool:
    a, b = dict(zip(prior.notes, prior.shape)), dict(zip(state.notes, state.shape))
    return all(n in a and n in b and a[n] == b[n] for n in held)


def options(grip: Grip, next_held: tuple[int, ...], flexible: bool) -> list[State]:
    cell = grip.cell
    if cell.pinned or not flexible:
        return [grip.original]
    limit = min(grip.span, max(2, width(cell.baseline)))
    full = shapes(cell.notes, limit, grip.cap, True)
    result = [grip.original]
    result.extend(State(cell.notes, s) for s in full if s != cell.baseline)
    if (
        grip.simplify
        and grip.rhythm
        and power_family(cell.notes)
        and limit > 2
        and not any(width(s) <= 2 for s in full)
    ):
        for n in cell.notes[1:-1]:
            if n in cell.held or n in next_held:
                continue
            if not any(other != n and (other - n) % 12 == 0 for other in cell.notes):
                continue
            kept = tuple(p for p in cell.notes if p != n)
            result.extend(State(kept, s) for s in shapes(kept, 2, grip.cap, True))
    return result


def power_penalty(state: State) -> float:
    """Favor adjacent fifths and one-skipped-string octaves over spread inversions."""
    if not power_family(state.notes):
        return 0.0
    penalty = 0.0
    for (a, (s, _)), (b, (t, _)) in pairwise(zip(state.notes, state.shape)):
        if b - a == 7:
            penalty += abs(s - t - 1)
        elif b - a == 12:
            penalty += abs(s - t - 2)
    return penalty


def cost(grip: Grip, state: State) -> float:
    cell = grip.cell
    changed = sum(
        dict(zip(cell.notes, cell.baseline)).get(p) != sf for p, sf in zip(state.notes, state.shape)
    )
    # Use the shipped timbre likelihood, but penalize spans above the requested comfort cap.
    candidate = Cell(state.notes, cell.held, state.shape, cell.evidence, cell.duration)
    return (
        local_cost(candidate, state.shape, Weights())
        + 10.0 * max(0, width(state.shape) - 2) ** 2
        + 0.06 * max(0.0, stretch_mm(state.shape) - 65)
        + changed
        + 10.0 * (len(cell.notes) - len(state.notes))
        + (2.0 * power_penalty(state) if grip.rhythm else 0.0)
    )


def motion(a: State, b: State, duration: float) -> float:
    x, y = position(a.shape), position(b.shape)
    jump = abs(x - y) if x is not None and y is not None else 0
    return min(1.0, 0.25 / max(0.125, duration)) * (0.4 * jump + max(0, jump - 5))


def refine_run(grips: list[Grip]) -> list[State]:
    original = [g.original for g in grips]
    if not grips or not any(width(g.cell.baseline) > 2 and not g.cell.pinned for g in grips):
        return original
    # Only tie-connected components containing a wide grip may change.
    flexible = [False] * len(grips)
    start = 0
    for end in range(1, len(grips) + 1):
        if end == len(grips) or not grips[end].cell.held:
            if any(width(g.cell.baseline) > 2 and not g.cell.pinned for g in grips[start:end]):
                flexible[start:end] = [True] * (end - start)
            start = end
    states = [
        options(g, grips[i + 1].cell.held if i + 1 < len(grips) else (), flexible[i])
        for i, g in enumerate(grips)
    ]
    # A dangling hold cannot be repaired by moving the original note.
    if grips[0].cell.held:
        states[0] = [original[0]]
    scores = [cost(grips[0], state) for state in states[0]]
    back: list[list[int]] = []
    for i in range(1, len(grips)):
        next_scores = []
        pointers = []
        for state in states[i]:
            score, index = min(
                (
                    value + motion(prior, state, grips[i - 1].cell.duration)
                    if compatible(prior, state, grips[i].cell.held)
                    else float("inf"),
                    j,
                )
                for j, (value, prior) in enumerate(zip(scores, states[i - 1]))
            )
            next_scores.append(score + cost(grips[i], state))
            pointers.append(index)
        if min(next_scores) == float("inf"):
            return original
        back.append(pointers)
        scores = next_scores
    index = min(range(len(scores)), key=scores.__getitem__)
    path = [states[-1][index]]
    for i in range(len(back) - 1, -1, -1):
        index = back[i][index]
        path.append(states[i][index])
    return path[::-1]


def candidate(source: Record, profile: Record, decisions: list[Record]) -> list[Record]:
    """Refine a copy of the published decision ledger, leaving shared staff untouched."""
    rows = deepcopy(decisions)
    phrases = {p["id"]: p for p in source["phrases"]}
    clock = ScoreClock.from_source(
        source, max(len(source.get("timeline", [])), max(p["bar"] for p in phrases.values()))
    )
    setups: dict[str, list[InstrumentSetup]] = {
        p.name: [s for s in p.setups if s.instrument == "guitar"]
        for p in map(Performer.from_record, performing_parts(profile))
    }
    physical = performed_bars(rows)
    for player, bars in groupby(sorted(physical), key=lambda key: key[0]):
        if len(setups[player]) != 1:
            continue
        setup = setups[player][0]
        runs: list[list[Grip]] = []
        prior = 0
        for key in bars:
            row = physical[key]
            bar = key[1]
            if row["instrument"] != "guitar":
                prior = 0
                continue
            if not runs or bar != prior + 1:
                runs.append([])
            prior = bar
            phrase = phrases[row["phrase"]]
            for i, duration in enumerate(clock.cell_lengths[bar - 1]):
                notes = tuple(row["cells"][i])
                held = tuple(row["continuations"][i])
                shape = tuple(tuple(pair) for pair in row["technique"][i]["string_fret"])
                assert len(notes) == len(shape)
                # Invalid baseline shapes are not license to invent new invalid shapes.
                legal = shape in shapes(notes, 3 if setup.level < 3 else 5, setup.max_fret, True)
                pinned = (
                    shared_staff(row) or not legal or i in phrase.get("musician_edited_steps", [])
                )
                cell = Cell(notes, held, shape, evidence_at(phrase, i), duration, pinned)
                runs[-1].append(
                    Grip(
                        cell,
                        setup.max_fret,
                        3 if setup.level < 3 else 5,
                        rhythm_proxy(row),
                        setup.simplify,
                        row,
                        i,
                    )
                )
        for run in runs:
            for grip, state in zip(run, refine_run(run)):
                if state == grip.original:
                    continue
                row, step = grip.row, grip.step
                row["technique"][step]["string_fret"] = [list(pair) for pair in state.shape]
                if state.notes != grip.cell.notes:
                    omitted = sorted(set(grip.cell.notes) - set(state.notes))
                    row["cells"] = list(row["cells"])
                    row["changes"] = list(row["changes"])
                    row["cells"][step] = list(state.notes)
                    row["changes"].append(
                        f"Comfort experiment: omitted octave doubling {omitted} at step {step + 1}."
                    )
    return rows
