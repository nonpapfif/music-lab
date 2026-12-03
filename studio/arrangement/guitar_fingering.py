"""Choose string/fret paths without changing performed notes or their ties."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from math import isfinite, log

from acoustic.guitar_string_evidence import MODEL_SHA256, TUNING
from arrangement.domain import InstrumentSetup, Performer, Record
from arrangement.percussion_parts import performed_bars
from arrangement.playability import fretting_fingers
from arrangement.score.clock import ScoreClock

Shape = tuple[tuple[int, int], ...]
Evidence = dict[int, list[float]]


@lru_cache(maxsize=8192)
def shapes(
    notes: tuple[int, ...], span: int, max_fret: int, four_fingers: bool
) -> tuple[Shape, ...]:
    result: list[Shape] = []

    def visit(placed: Shape, used: set[int], frets: tuple[int, ...]) -> None:
        if len(placed) == len(notes):
            if not four_fingers or fretting_fingers([list(pair) for pair in placed]) <= 4:
                result.append(placed)
            return
        pitch = notes[len(placed)]
        for axis, open_note in enumerate(TUNING):
            string = 6 - axis
            fret = pitch - open_note
            if string in used or not 0 <= fret <= max_fret:
                continue
            active = (*frets, fret) if fret else frets
            if active and max(active) - min(active) > span:
                continue
            visit((*placed, (string, fret)), used | {string}, active)

    if len(notes) <= 6:
        visit((), set(), ())
    return tuple(result)


@dataclass(frozen=True)
class Weights:
    # Conditional chord-shape likelihood fit on GuitarSet players 00 and 01 only.
    fret: float = 0.09212874
    open: float = 0.82365730
    span: float = 0.87207656
    gap: float = 0.93808852
    crossing: float = 0.78308926
    motion: float = 0.4
    string_motion: float = 0.10
    audio: float = 4.0


@dataclass
class Cell:
    notes: tuple[int, ...]
    held: tuple[int, ...]
    baseline: Shape
    evidence: Evidence
    duration: float = 0.125
    pinned: bool = False


def position(shape: Shape) -> int | None:
    return min((f for _, f in shape if f), default=None)


def width(shape: Shape) -> int:
    frets = [f for _, f in shape if f]
    return max(frets) - min(frets) if frets else 0


def shape_features(notes: tuple[int, ...], shape: Shape) -> tuple[float, ...]:
    strings = sorted(s for s, _ in shape)
    frets = [f for _, f in shape]
    ordered = [s for _, (s, _) in sorted(zip(notes, shape))]
    return (
        sum(frets),
        frets.count(0),
        width(shape),
        strings[-1] - strings[0] + 1 - len(strings) if strings else 0,
        sum(a < b for a, b in pairwise(ordered)),
    )


def local_cost(cell: Cell, shape: Shape, weights: Weights) -> float:
    cost = sum(
        x * w
        for x, w in zip(
            shape_features(cell.notes, shape),
            (weights.fret, weights.open, weights.span, weights.gap, weights.crossing),
        )
    )
    if weights.audio:
        for pitch, (string, fret) in zip(cell.notes, shape):
            probabilities = cell.evidence.get(pitch)
            if probabilities is None:
                continue
            # Silence / conflicting pitch estimates should not force a position.
            peak = max(probabilities)
            if peak < 0.05:
                continue
            p = probabilities[string - 1]
            if fret > 19:
                p = 0.05
            cost += weights.audio * log((peak + 0.05) / (p + 0.05))
    return cost


def transition(prior: Cell, a: Shape, cell: Cell, b: Shape, weights: Weights) -> float:
    previous = dict(zip(prior.notes, a))
    current = dict(zip(cell.notes, b))
    if any(n not in previous or previous[n] != current.get(n) for n in cell.held):
        return float("inf")
    old, new = position(a), position(b)
    motion = abs(old - new) if old is not None and new is not None else 0
    # A longer rest gives the player time to reposition.
    scale = min(1.0, 0.25 / max(0.125, prior.duration))
    string_motion = 0
    if len(a) == len(b) == 1:
        string_motion = abs(a[0][0] - b[0][0])
    return scale * (weights.motion * motion + weights.string_motion * string_motion)


def optimize(
    cells: list[Cell], span: int, max_fret: int, four_fingers: bool, weights: Weights | None = None
) -> list[Shape]:
    """Exact Viterbi over legal chord shapes; protect existing ties and the baseline."""
    if not cells:
        return []
    weights = weights or Weights()
    baseline = [c.baseline for c in cells]
    has_audio = any(max(c.evidence[n]) >= 0.05 for c in cells for n in c.notes if n in c.evidence)
    if not weights.audio or not has_audio:
        return baseline
    attacks = [
        fret
        for cell in cells
        for note, (_, fret) in zip(cell.notes, cell.baseline)
        if note not in cell.held
    ]
    # A coherent open-position passage is a strong score cue. In this case
    # preserve ringing open strings rather than trust contradictory audio
    # estimates from a model trained largely on other guitar timbres.
    if (
        len(attacks) >= 4
        and 3 * attacks.count(0) >= 2 * len(attacks)
        and 10 * sum(f <= 4 for f in attacks) >= 9 * len(attacks)
    ):
        return baseline
    candidates = [
        (c.baseline,)
        if c.pinned
        else shapes(c.notes, span, max_fret, four_fingers) or (c.baseline,)
        for c in cells
    ]
    scores = [local_cost(cells[0], s, weights) for s in candidates[0]]
    back: list[list[int]] = []
    for step, cell in enumerate(cells[1:], 1):
        current = []
        pointers = []
        for shape in candidates[step]:
            value, index = min(
                (score + transition(cells[step - 1], prior, cell, shape, weights), i)
                for i, (score, prior) in enumerate(zip(scores, candidates[step - 1]))
            )
            current.append(value + local_cost(cell, shape, weights))
            pointers.append(index)
        if min(current) == float("inf"):
            return [c.baseline for c in cells]
        back.append(pointers)
        scores = current
    state = min(range(len(scores)), key=scores.__getitem__)
    path = [candidates[-1][state]]
    for step in range(len(back) - 1, -1, -1):
        state = back[step][state]
        path.append(candidates[step][state])
    return path[::-1]


def evidence_at(phrase: Record, step: int) -> Evidence:
    """Use only original, unedited note cells and the pinned model's evidence."""
    evidence = phrase.get("guitar_string_evidence")
    if (
        not isinstance(evidence, dict)
        or evidence.get("model_sha256") != MODEL_SHA256
        or step in phrase.get("musician_edited_steps", [])
    ):
        return {}
    scores = evidence.get("scores")
    if not isinstance(scores, list) or step >= len(scores) or not isinstance(scores[step], dict):
        return {}
    original = phrase.get("cells") or []
    if step >= len(original):
        return {}
    result = {}
    for note in original[step]:
        row = scores[step].get(str(note))
        if (
            isinstance(row, list)
            and len(row) == 6
            and all(type(p) in (float, int) and isfinite(p) and 0 <= p <= 1 for p in row)
        ):
            result[note] = row
    return result


def shared_staff(row: Record) -> bool:
    return any(
        row.get(field)
        for field in ("cover_performance", "shared_cover", "layer_performance", "shared_layers")
    )


def assign_run(
    rows: list[Record], setup: InstrumentSetup, phrases: dict[str, Record], clock: ScoreClock
) -> None:
    cells = []
    for row in rows:
        lengths = clock.cell_lengths[row["bar"] - 1]
        phrase = phrases[row["phrase"]]
        for step, (notes, held, technique) in enumerate(
            zip(row["cells"], row["continuations"], row["technique"])
        ):
            shape = tuple(tuple(pair) for pair in technique["string_fret"])
            cells.append(
                Cell(
                    tuple(notes),
                    tuple(held),
                    shape,
                    evidence_at(phrase, step),
                    lengths[step] if step < len(lengths) else 0.125,
                    # Do not disrupt the already admitted multi-source performance.
                    shared_staff(row),
                )
            )
    path = optimize(cells, 3 if setup.level < 3 else 5, setup.max_fret, True)
    index = 0
    for row in rows:
        for technique in row["technique"]:
            if not shared_staff(row):
                technique["string_fret"] = [list(pair) for pair in path[index]]
            index += 1


def assign_guitar_positions(source: Record, roster: list[Performer], rows: list[Record]) -> None:
    """Refine TAB after physical admission; preserve allocation and covered shapes."""
    setups = {
        (p.name, setup.index): setup
        for p in roster
        for setup in p.setups
        if setup.instrument == "guitar"
    }
    physical = performed_bars(rows)
    if not any(r["instrument"] == "guitar" for r in physical.values()):
        return
    phrases = {p["id"]: p for p in source["phrases"]}
    clock = ScoreClock.from_source(
        source, max(len(source.get("timeline", [])), max(p["bar"] for p in phrases.values()))
    )
    run: list[Record] = []
    active = None
    for (player, bar), row in sorted(physical.items()):
        if row["instrument"] != "guitar":
            continue
        key = player, row["_setup_index"]
        if run and (key != active or bar != run[-1]["bar"] + 1):
            assert active is not None
            assign_run(run, setups[active], phrases, clock)
            run = []
        active = key
        run.append(row)
    if run:
        assert active is not None
        assign_run(run, setups[active], phrases, clock)
