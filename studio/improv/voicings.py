"""Source-backed guitar shapes. Frets run from low E to high E; None means mute."""

from __future__ import annotations

import json
from functools import cache, lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from improv.theory import Chord

LIBRARY = Path(__file__).with_name("voicings.json")
OPEN = (40, 45, 50, 55, 59, 64)
FRETS = 22
Frets = tuple[int | None, ...]
Kinds = dict[tuple[str, Frets], str | None]
DEGREE = {
    "1": 0,
    "2": 2,
    "b3": 3,
    "3": 4,
    "4": 5,
    "b5": 6,
    "5": 7,
    "#5": 8,
    "6": 9,
    "bb7": 9,
    "b7": 10,
    "7": 11,
    "b9": 1,
    "9": 2,
    "#9": 3,
    "11": 5,
    "#11": 6,
    "b13": 8,
    "13": 9,
}


class Placement(NamedTuple):
    frets: Frets
    midi: tuple[int, ...]
    pcs: frozenset[int]
    formula: frozenset[int]
    families: tuple[str, ...]
    kind: str

    @property
    def bass(self) -> int:
        return min(self.midi) % 12


def _families(row: dict) -> tuple[str, ...]:
    family = row["family"]
    if row["quality"] == "5":
        return ("power",)
    if family in ("triad", "shell"):
        return (family,)
    if family in ("drop2", "drop3", "drop2&4"):
        # The 4-note button includes all eligible drop families. Some are
        # also explicitly taught as funk voicings in the source material.
        return ("drop2", "funk") if "funk_rnb" in row["other_families"] else ("drop2",)
    if family.startswith("rootless") or family in ("quartal", "funk_rnb", "jazz_extension"):
        return ("funk",)
    return ()


def _placements(row: dict) -> list[tuple[int, Placement]]:
    shape = row["shape"]
    used = [i for i, f in enumerate(shape) if f is not None]
    # Only the string immediately above the bass can be skipped.
    if used[1] - used[0] > 2 or used[-1] - used[1] != len(used) - 2:
        return []
    phase = row["anchor"]["root_pc_at_zero"]
    formula = {DEGREE[d] for d in row["formula"]}
    omissions = {DEGREE[d] for d in row["omissions"]}
    notes = tuple(OPEN[i] + shape[i] for i in used)
    sounded = {(n - phase) % 12 for n in notes}
    if sounded != formula - omissions:
        raise ValueError(f"Voicing {row['id']} does not match its declared formula")
    top = (max(notes) - phase) % 12
    tensions = {DEGREE[d] for d in row["formula"] if d.endswith(("9", "11", "13"))}
    kind = "ct"
    if len(used) <= 3:
        kind = "sh3"
    elif sum((n - phase) % 12 == top for n in notes) > 1:
        kind = "dbl"
    elif top in tensions:
        kind = "ten"

    # Zero in a movable shape is a relative offset, never an open string.
    # For an absolute open shape the phase is the pitch class of open_key.
    limit = FRETS - max(shape[i] for i in used)
    bases = range(1, limit + 1) if row["movable"] else (0,)
    families = _families(row)
    out = []
    for base in bases:
        root = (phase + base) % 12
        frets = tuple(None if f is None else f + base for f in shape)
        midi = tuple(n + base for n in notes)
        pcs = frozenset(n % 12 for n in midi)
        full = frozenset((i + root) % 12 for i in formula)
        out.append((root, Placement(frets, midi, pcs, full, families, kind)))
    return out


@cache
def _index() -> tuple[list[list[Placement]], list[list[Placement]]]:
    roots: list[list[Placement]] = [[] for _ in range(12)]
    basses: list[list[Placement]] = [[] for _ in range(12)]
    rows = json.loads(LIBRARY.read_text(encoding="utf-8"))
    # Stable ties in the client favor independently attested shapes.
    for row in sorted(rows, key=lambda r: not r["common"]):
        for root, shape in _placements(row):
            roots[root].append(shape)
            basses[shape.bass].append(shape)
    return roots, basses


@lru_cache(maxsize=512)
def comp(chord: Chord, slash: bool) -> tuple[str, tuple[Placement, ...]]:
    roots, basses = _index()
    # A printed extension can omit intermediate degrees, but only where the
    # source actually omits them. Never add an unrequested sounding tension.
    exact = tuple(
        g
        for g in roots[chord.root]
        if g.pcs <= chord.pcs <= g.formula and (not slash or g.bass == chord.bass)
    )
    if exact:
        return "exact", exact

    # A slash bass outside the formula may require a different reading of
    # the same physical shape. Preserve the guide tones and maximize coverage.
    allowed = chord.pcs | {chord.bass}
    subset = [g for g in basses[chord.bass] if chord.guide <= g.pcs <= allowed]
    if subset:
        size = max(len(g.pcs) for g in subset)
        return "subset", tuple(g for g in subset if len(g.pcs) == size)
    return "legacy", ()


def kinds(shapes: tuple[Placement, ...], bass: int) -> Kinds:
    found: Kinds = {}
    for g in shapes:
        for family in g.families:
            found.setdefault((family, g.frets), None)
        # Auto uses the Shell+top pool. Also expose source-family grips there
        # when they carry the chart bass; never modify the sounding strings.
        if g.bass == bass:
            found.setdefault(("top", g.frets), g.kind)
        elif not g.families:
            family = "triad" if len(g.formula) == 3 else "drop2" if len(g.midi) == 4 else "funk"
            found.setdefault((family, g.frets), None)
    return found


@lru_cache(maxsize=512)
def played(chord: Chord, heard: frozenset[int]) -> tuple[str, tuple[tuple[Frets, str], ...]]:
    if not heard - {chord.bass}:
        return "none", ()
    allowed = heard | chord.pcs | {chord.bass}
    best = (False, 0)
    found: dict[Frets, str] = {}
    for g in _index()[1][chord.bass]:
        if not g.pcs <= allowed or not (g.pcs & heard) - {chord.bass}:
            continue
        # Keep the melody on the highest played string with a single top.
        if max(g.midi[:-1]) >= g.midi[-1]:
            continue
        # Exact first. Retain all equally good overlaps for the player's
        # position and voice-leading decision, not only the sparsest ones.
        score = (g.pcs == heard, len(g.pcs & heard))
        if score > best:
            best = score
            found.clear()
        if score == best:
            found[g.frets] = "full" if len(g.midi) >= 4 else "thin"
    if not found:
        return "none", ()
    return ("exact" if best[0] else "overlap"), tuple(found.items())
