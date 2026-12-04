"""Whole-song binary optimization for performers with multiple instrument setups."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from arrangement.domain import Performer, Record
from arrangement.playability import Choice, sings_lead


@dataclass(frozen=True)
class Candidate:
    phrase_index: int
    bar: int
    choice: Choice
    host: int | None = None


def schedule(
    phrases: list[Record],
    options: list[list[Choice]],
    roster: list[Performer],
    layers: Sequence[tuple[int, Choice, Choice]] = (),
) -> list[Choice | None]:
    """Select one setup per phrase; a layer counts only if its keyboard host is selected.

    Layers are optional second keyboard parts on an already selected host staff. They are
    reported as unselected here and admitted by the physical layer-sharing pass.
    """
    candidates = [
        Candidate(i, phrases[i]["bar"], choice)
        for i, group in enumerate(options)
        for choice in group
    ]
    hosts = {id(c.choice): i for i, c in enumerate(candidates)}
    candidates.extend(
        Candidate(i, phrases[i]["bar"], layer, hosts[id(host)]) for i, host, layer in layers
    )
    chosen: list[Choice | None] = [None] * len(phrases)
    if not candidates:
        return chosen
    # Each row is a mutually exclusive group. Pairwise setup rows enforce switch preparation.
    exclusive: dict[tuple[object, ...], list[int]] = defaultdict(list)
    setups: dict[tuple[str, int, str], list[int]] = defaultdict(list)
    for i, entry in enumerate(candidates):
        choice, bar = entry.choice, entry.bar
        exclusive["phrase", entry.phrase_index].append(i)
        if entry.host is not None:
            exclusive["layer", choice.player, bar].append(i)
            continue
        exclusive["player", choice.player, bar].append(i)
        if choice.setup.equipment:
            exclusive["gear", choice.setup.equipment, bar].append(i)
        setups[choice.player, bar, choice.setup.instrument].append(i)
    groups = list(exclusive.values())
    for player in roster:
        if len(player.setups) < 2:
            continue
        sounds = sorted({setup.instrument for setup in player.setups})
        bars = sorted({bar for name, bar, _ in setups if name == player.name})
        for a in bars:
            for b in range(a + 1, a + player.switch_rest_bars + 1):
                for first, second in combinations(sounds, 2):
                    for left, right in [(first, second), (second, first)]:
                        before = setups.get((player.name, a, left))
                        after = setups.get((player.name, b, right))
                        if before and after:
                            groups.append(before + after)
    row_numbers = [i for i, g in enumerate(groups) for _ in g]
    columns = [col for group in groups for col in group]
    coefficients = [1] * len(columns)
    ceilings = [1] * len(groups)
    for i, entry in enumerate(candidates):
        if entry.host is not None:
            row_numbers.extend([len(ceilings)] * 2)
            columns.extend([i, entry.host])
            coefficients.extend([1, -1])
            ceilings.append(0)
    # A link pays only if both adjacent bars retain the same role, owner and instrument.
    assignments: dict[tuple[int, str, str, str], list[int]] = defaultdict(list)
    for idx, candidate in enumerate(candidates):
        if candidate.host is not None:
            continue
        role = phrases[candidate.phrase_index]["role"]
        assignments[
            candidate.bar, role, candidate.choice.player, candidate.choice.setup.instrument
        ].append(idx)
    count = len(candidates)
    for (bar, role, player_name, instrument), before in assignments.items():
        after = assignments.get((bar + 1, role, player_name, instrument))
        if not after:
            continue
        for group in [before, after]:
            row_numbers.extend([len(ceilings)] * (len(group) + 1))
            columns.extend([count, *group])
            coefficients.extend([1, *([-1] * len(group))])
            ceilings.append(0)
        count += 1
    matrix = coo_matrix(
        (coefficients, (row_numbers, columns)), shape=(len(ceilings), count)
    ).tocsr()
    constraints = [LinearConstraint(matrix, -np.inf, ceilings)]
    base = {p.name: p.setups[0].instrument for p in roster}
    links = count - len(candidates)
    objectives = [
        np.array([float(phrases[c.phrase_index]["required"]) for c in candidates] + [0.0] * links),
        np.array(
            [float(sings_lead(phrases[c.phrase_index], c.choice)) for c in candidates]
            + [0.0] * links
        ),
        np.array(
            [1.0 + phrases[c.phrase_index].get("importance", 1) for c in candidates] + [0.0] * links
        ),
        np.array([float(c.choice.quality) for c in candidates] + [0.0] * links),
        np.array(
            [float(c.choice.setup.instrument == base[c.choice.player]) for c in candidates]
            + [2.0] * links
        ),
    ]
    for weights in objectives:
        solution = milp(
            -weights,
            integrality=np.ones(count, dtype=np.int32),
            bounds=Bounds(0, 1),
            constraints=constraints,
            options={"mip_rel_gap": 0.0},
        )
        if not solution.success or solution.x is None:
            raise RuntimeError(f"Whole-song allocation failed: {solution.message}")
        best = float(weights @ np.rint(solution.x))
        constraints.append(LinearConstraint(weights.reshape(1, -1), best - 1e-7, np.inf))
    assert solution.x is not None
    for selected, candidate in zip(solution.x, candidates):
        if selected > 0.5 and candidate.host is None:
            chosen[candidate.phrase_index] = candidate.choice
    return chosen
