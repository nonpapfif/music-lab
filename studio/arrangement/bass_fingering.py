"""Choose bass string/fret paths without changing performed notes or their ties."""

from dataclasses import dataclass
from functools import lru_cache

from arrangement.domain import InstrumentSetup, Performer, Record
from arrangement.percussion_parts import performed_bars
from arrangement.score.clock import ScoreClock

# Four-string standard tuning, low to high (E1 A1 D2 G2). String 4 is the low E.
TUNING = (28, 33, 38, 43)
Shape = tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class Weights:
    # Selected on the IDMT-SMT-BASS-SINGLE-TRACKS tune split only (six recordings).
    fret: float = 0.05
    open: float = 1.0
    motion: float = 0.2
    string_motion: float = 0.0
    # Frets reachable without moving the hand (one finger per fret).
    window: int = 3


@dataclass
class Cell:
    notes: tuple[int, ...]
    held: tuple[int, ...]
    baseline: Shape
    # Silence in seconds since the previous sounding cell of the same run.
    rest: float = 0.0
    pinned: bool = False


@lru_cache(maxsize=4096)
def shapes(notes: tuple[int, ...], span: int, max_fret: int) -> tuple[Shape, ...]:
    result: list[Shape] = []

    def visit(placed: Shape, used: set[int], frets: tuple[int, ...]) -> None:
        if len(placed) == len(notes):
            result.append(placed)
            return
        pitch = notes[len(placed)]
        for axis, open_note in enumerate(TUNING):
            string = len(TUNING) - axis
            fret = pitch - open_note
            if string in used or not 0 <= fret <= max_fret:
                continue
            active = (*frets, fret) if fret else frets
            if active and max(active) - min(active) > span:
                continue
            visit((*placed, (string, fret)), used | {string}, active)

    if len(notes) <= len(TUNING):
        visit((), set(), ())
    return tuple(result)


def position(shape: Shape) -> int | None:
    return min((f for _, f in shape if f), default=None)


def local_cost(shape: Shape, weights: Weights) -> float:
    return sum(weights.fret * fret + (weights.open if fret == 0 else 0.0) for _, fret in shape)


def transition(prior: Cell, a: Shape, cell: Cell, b: Shape, weights: Weights) -> float:
    previous = dict(zip(prior.notes, a))
    current = dict(zip(cell.notes, b))
    if any(n not in previous or previous[n] != current.get(n) for n in cell.held):
        return float("inf")
    old, new = position(a), position(b)
    motion = max(0, abs(old - new) - weights.window) if old is not None and new is not None else 0
    string_motion = abs(a[0][0] - b[0][0]) if len(a) == len(b) == 1 else 0
    # A longer rest gives the player time to reposition.
    scale = min(1.0, 0.25 / max(0.125, cell.rest))
    return scale * (weights.motion * motion + weights.string_motion * string_motion)


def optimize(
    cells: list[Cell], span: int, max_fret: int, weights: Weights | None = None
) -> list[Shape]:
    """Exact Viterbi over legal shapes of sounding cells; keep ties and pinned cells."""
    weights = weights or Weights()
    if not cells:
        return []
    candidates = [
        (c.baseline,) if c.pinned else shapes(c.notes, span, max_fret) or (c.baseline,)
        for c in cells
    ]
    scores = [local_cost(s, weights) for s in candidates[0]]
    back: list[list[int]] = []
    for step, cell in enumerate(cells[1:], 1):
        current = []
        pointers = []
        for shape in candidates[step]:
            value, index = min(
                (score + transition(cells[step - 1], prior, cell, shape, weights), i)
                for i, (score, prior) in enumerate(zip(scores, candidates[step - 1]))
            )
            current.append(value + local_cost(shape, weights))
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


def assign_run(rows: list[Record], setup: InstrumentSetup, clock: ScoreClock) -> None:
    cells: list[Cell] = []
    slots: list[tuple[Record, int]] = []
    rest = 0.0
    for row in rows:
        lengths = clock.cell_lengths[row["bar"] - 1]
        covered = bool(row.get("cover_performance") or row.get("shared_cover"))
        for step, (notes, held, technique) in enumerate(
            zip(row["cells"], row["continuations"], row["technique"])
        ):
            length = lengths[step] if step < len(lengths) else 0.125
            if not notes:
                rest += length
                continue
            shape = tuple((s, f) for s, f in technique["string_fret"])
            cells.append(Cell(tuple(notes), tuple(held), shape, rest, covered))
            slots.append((row, step))
            rest = 0.0
    path = optimize(cells, 3 if setup.level < 3 else 5, setup.max_fret)
    for (row, step), shape in zip(slots, path):
        if not (row.get("cover_performance") or row.get("shared_cover")):
            row["technique"][step]["string_fret"] = [list(pair) for pair in shape]


def assign_bass_positions(source: Record, roster: list[Performer], rows: list[Record]) -> None:
    """Refine bass TAB after physical admission; preserve allocation and covered shapes."""
    setups = {
        (p.name, setup.index): setup
        for p in roster
        for setup in p.setups
        if setup.instrument == "bass"
    }
    physical = performed_bars(rows)
    if not any(r["instrument"] == "bass" for r in physical.values()):
        return
    phrases = source["phrases"]
    clock = ScoreClock.from_source(
        source, max(len(source.get("timeline", [])), max(p["bar"] for p in phrases))
    )
    run: list[Record] = []
    active = None
    for (player, bar), row in sorted(physical.items()):
        if row["instrument"] != "bass":
            continue
        key = player, row["_setup_index"]
        if run and (key != active or bar != run[-1]["bar"] + 1):
            assert active is not None
            assign_run(run, setups[active], clock)
            run = []
        active = key
        run.append(row)
    if run:
        assert active is not None
        assign_run(run, setups[active], clock)
