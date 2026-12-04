"""Cover additional pitched sources without displacing the core band performance."""

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations

from arrangement.domain import Cells, InstrumentSetup, Performer, Record
from arrangement.playability import (
    allocation_family,
    fret_assignment,
    fretting_fingers,
    keyboard_shape,
    source_family,
)
from arrangement.score.clock import ScoreClock

CORE = {"vocals", "drums", "bass", "guitar", "keys", "synth"}
COVER = {"guitar", "keys", "synth"}
GUITAR_TUNING = (40, 45, 50, 55, 59, 64)


def additional_source(phrase: Record, *, share_layers: bool = False) -> bool:
    family = allocation_family(phrase.get("instrument"), share_layers)
    if family == "vocals":
        return phrase.get("base_role", phrase["role"]) == "backing"
    return family is not None and family not in CORE | {
        "mix",
        "lead guitar",
        "rhythm guitar",
        "synth lead",
    }


@dataclass(frozen=True)
class CoverNote:
    pitch: int
    start: int
    end: int
    melody: bool
    carried: bool


def note_events(phrase: Record) -> list[CoverNote]:
    cells = phrase["cells"] or []
    holds = phrase.get("continuations") or [[] for _ in cells]
    events = []
    for i, cell in enumerate(cells):
        attacks = set(cell) - set(holds[i])
        for pitch in cell:
            if i and pitch in holds[i] and pitch in cells[i - 1]:
                continue
            end = i + 1
            while end < len(cells) and pitch in holds[end] and pitch in cells[end]:
                end += 1
            events.append(
                CoverNote(pitch, i, end, pitch == max(attacks or set(cell)), pitch in holds[i])
            )
    return events


def function(phrase: Record, events: list[CoverNote], steps: int) -> str:
    attacks = [n for n in events if not n.carried]
    cells = phrase["cells"]
    mono = sum(len(c) == 1 for c in cells)
    active = sum(bool(c) for c in cells)
    average = sum(n.end - n.start for n in events) / max(1, len(events))
    rhythm = len({n.start for n in attacks})
    if average >= steps * 1.5 and rhythm <= 4:
        return "pad/sustain"
    if rhythm >= 3 and average <= steps / 2 and mono < active * 0.7:
        return "rhythmic stab"
    if rhythm >= 2 and mono >= active * 0.7:
        if phrase.get("role") == "hook" or len({n.pitch for n in attacks}) < rhythm * 0.6:
            return "riff"
        return "lead line" if phrase["required"] else "counter-melody"
    return "harmony"


def suggested_sound(phrase: Record, role: str, instrument: str, busy: bool) -> str:
    if instrument == "keys":
        return "piano (shared tone)" if busy else "piano"
    if instrument == "guitar":
        if busy:
            return "current guitar tone"
        return "sustained clean guitar" if role == "pad/sustain" else "articulated guitar"
    family = source_family(phrase.get("instrument")) or ""
    for word, patch in (
        ("string", "string ensemble"),
        ("brass", "brass"),
        ("organ", "organ"),
        ("woodwind", "woodwind lead"),
        ("reed", "reed lead"),
        ("pipe", "flute lead"),
        ("bell", "bell/pluck"),
        ("mallet", "mallet"),
        ("choir", "choir pad"),
        ("vocal", "choir pad"),
        ("pad", "soft pad"),
        ("effect", "synth effect"),
        ("pluck", "pluck"),
    ):
        if word in family:
            return patch
    if role == "pad/sustain":
        return "soft pad"
    if role in {"riff", "rhythmic stab"}:
        return "short synth stab"
    if role == "harmony":
        return "polyphonic synth"
    return "synth lead"


def positions(cell: list[int], shape: Record) -> dict[int, int]:
    if "string_fret" in shape:
        return {n: f[0] for n, f in zip(cell, shape["string_fret"])}
    return {n: i for i, hand in enumerate(shape["hands"]) for n in hand}


def shape_for(notes: list[int], setup: InstrumentSetup, fixed: dict[int, int]) -> Record | None:
    if len(notes) > setup.polyphony or any(not setup.low <= n <= setup.high for n in notes):
        return None
    if setup.instrument == "guitar":
        fingers = fret_assignment(
            notes,
            GUITAR_TUNING,
            3 if setup.level < 3 else 5,
            fixed,
            max_fret=setup.max_fret,
            max_fingers=4,
        )
        if fingers is None:
            return None
        return {"string_fret": fingers}
    hands = keyboard_shape(notes, setup, fixed)
    return {"hands": hands} if hands is not None else None


def invalid_live_guitar(shape: Record, setup: InstrumentSetup) -> bool:
    fingers = shape["string_fret"]
    return any(f > setup.max_fret for _, f in fingers) or fretting_fingers(fingers) > 4


def enforce_live_frets(roster: list[Performer], rows: list[Record], cover: bool) -> None:
    """Repair core shapes for the physical guitar, independently of layer coverage."""
    setups = {
        (p.name, setup.index): setup
        for p in roster
        for setup in p.setups
        if setup.instrument == "guitar"
    }
    guitars = []
    for row in rows:
        if row["status"] != "assigned" or row["instrument"] != "guitar":
            continue
        setup = setups[row["player"], row["_setup_index"]]
        if cover or setup.max_fret < 24:
            guitars.append((row, setup))
    if not any(
        invalid_live_guitar(shape, setup) for row, setup in guitars for shape in row["technique"]
    ):
        return
    previous: dict[str, tuple[Record, dict[int, int]]] = {}
    for row, setup in sorted(guitars, key=lambda pair: pair[0]["bar"]):
        prior = previous.get(row["player"])
        last: dict[int, int] = {}
        if (
            prior
            and prior[0]["bar"] == row["bar"] - 1
            and all(
                prior[0][key] == row[key]
                for key in ("source_instrument", "base_role", "_setup_index")
            )
        ):
            last = prior[1]
        for step, (cell, held, shape) in enumerate(
            zip(row["cells"], row["continuations"], row["technique"])
        ):
            fixed = {n: last[n] for n in held if n in last}
            if invalid_live_guitar(shape, setup):
                notes = list(cell)
                new_shape = shape_for(notes, setup, fixed) or shape_for(notes, setup, {})
                if new_shape is None:
                    # Rare invalid core shapes: retain the largest legal subset,
                    # preferring the outside voices and source attacks.
                    ordered = sorted(notes)
                    for size in range(len(ordered) - 1, -1, -1):
                        subsets = sorted(
                            combinations(ordered, size),
                            key=lambda group: (
                                ordered[-1] in group,
                                ordered[0] in group,
                                sum(n not in held for n in group),
                            ),
                            reverse=True,
                        )
                        for subset in subsets:
                            candidate = list(subset)
                            new_shape = shape_for(candidate, setup, fixed) or shape_for(
                                candidate, setup, {}
                            )
                            if new_shape is not None:
                                notes = candidate
                                break
                        if new_shape is not None:
                            break
                    change = (
                        f"chord reduced to fit the {setup.max_fret}-fret guitar"
                        if any(f > setup.max_fret for _, f in shape["string_fret"])
                        else "chord reduced to fit four fretting fingers"
                    )
                    if change not in row["changes"]:
                        row["changes"].append(change)
                assert new_shape is not None
                row["cells"][step] = cell = notes
                row["technique"][step] = shape = new_shape
            current = positions(cell, shape)
            new_holds = [n for n in held if n in current and n in last and current[n] == last[n]]
            if new_holds != held:
                row["continuations"][step] = new_holds
                change = f"held note rearticulated for the {setup.max_fret}-fret guitar"
                if change not in row["changes"]:
                    row["changes"].append(change)
            last = current
        previous[row["player"]] = (row, last)


@dataclass
class Realization:
    cells: Cells
    holds: Cells
    shapes: list[Record]
    physical: Record
    matched: int
    melody: int
    changes: list[str]
    carried: dict[int, int]
    ending: dict[int, int]


def reduce_into(
    events: list[CoverNote],
    setup: InstrumentSetup,
    occupied: Record | None,
    size: int,
    duration: float,
) -> Realization | None:
    """Admit whole note spans while keeping existing attacks, fingering and hand allocation."""
    if occupied:
        current = occupied.get("cover_performance") or occupied.get("layer_performance") or occupied
        physical = {key: deepcopy(current[key]) for key in ("cells", "continuations", "technique")}
        cells, holds, shapes = (physical[k] for k in ("cells", "continuations", "technique"))
    else:
        cells = [[] for _ in range(size)]
        holds = [[] for _ in range(size)]
        shapes = [shape_for([], setup, {}) or {} for _ in range(size)]
        physical = {"cells": cells, "continuations": holds, "technique": shapes}
    part: Cells = [[] for _ in cells]
    part_holds: Cells = [[] for _ in cells]
    changes: set[str] = set()
    matched = melody = 0
    carried: dict[int, int] = {}
    ending: dict[int, int] = {}
    # Never add attacks beyond the declared skill's approximate density, unless the
    # already-protected part was denser. In that case do not increase its attack rate.
    attacks = {i for i, (c, h) in enumerate(zip(cells, holds)) if set(c) - set(h)}
    max_attacks = max(len(attacks), int(duration * (3, 5, 7, 10, 14)[setup.level - 1]))
    for note in sorted(events, key=lambda n: (not n.melody, n.start, -n.pitch)):
        if note.start not in attacks and len(attacks) >= max_attacks:
            continue
        octaves = sorted(
            (n for n in range(setup.low, setup.high + 1) if n % 12 == note.pitch % 12),
            key=lambda n: (abs(n - note.pitch), n),
        )
        if not setup.simplify:
            octaves = [n for n in octaves if n == note.pitch]
        for pitch in octaves:
            proposed = []
            fixed_note: dict[int, int] = {}
            for i in range(note.start, note.end):
                if pitch in cells[i]:
                    break
                fixed = positions(cells[i], shapes[i]) | fixed_note
                notes = sorted([*cells[i], pitch])
                shape = shape_for(notes, setup, fixed)
                if shape is None:
                    break
                fixed_note = {pitch: positions(notes, shape)[pitch]}
                proposed.append((notes, shape))
            if len(proposed) != note.end - note.start:
                continue
            for i, (notes, shape) in enumerate(proposed, note.start):
                cells[i] = notes
                shapes[i] = shape
                part[i].append(pitch)
                if i != note.start:
                    holds[i] = sorted([*holds[i], pitch])
                    part_holds[i].append(pitch)
            attacks.add(note.start)
            if pitch != note.pitch:
                changes.add("octave displacement for non-band coverage")
            if note.carried:
                carried[note.pitch] = pitch
            if note.end == size:
                ending[note.pitch] = pitch
            matched += 1
            melody += int(note.melody)
            break
    if not matched or (matched < len(events) and not setup.simplify):
        return None
    if matched < len(events):
        changes.add(f"{len(events) - matched} source notes omitted at live-play limits")
    own_shapes: list[Record] = []
    for cell, physical_notes, shape in zip(part, cells, shapes):
        cell.sort()
        if setup.instrument == "guitar":
            own_shapes.append(
                {
                    "string_fret": [
                        f for n, f in zip(physical_notes, shape["string_fret"]) if n in cell
                    ]
                }
            )
        else:
            own_shapes.append(
                {"hands": [[n for n in hand if n in cell] for hand in shape["hands"]]}
            )
    return Realization(
        part, part_holds, own_shapes, physical, matched, melody, sorted(changes), carried, ending
    )


def fit(role: str, instrument: str, sound: str) -> int:
    if instrument == "synth":
        return 3 if sound != "polyphonic synth" or role == "pad/sustain" else 1
    if instrument == "guitar":
        return 3 if role in {"riff", "rhythmic stab"} else 0
    return 3 if role == "harmony" else 1


def supports_cover(phrase: Record, setup: InstrumentSetup) -> bool:
    roles = {phrase["role"], phrase.get("base_role", phrase["role"])}
    return (
        setup.instrument in COVER
        and bool(roles & setup.roles)
        and (phrase["level"] <= setup.level or setup.simplify)
    )


def cover_sources(
    source: Record, roster: list[Performer], rows: list[Record], *, share_layers: bool = False
) -> None:
    """Allocate unresolved non-band parts on spare or compatible occupied setups."""
    phrases = {p["id"]: p for p in source["phrases"]}
    count = max(max(p["bar"] for p in phrases.values()), len(source.get("timeline", [])))
    clock = ScoreClock.from_source(source, count)
    bookings = {
        (r["player"], r["bar"]): r
        for r in rows
        if r["status"] == "assigned"
        and not (r.get("shared_layers") and not r.get("layer_performance"))
    }
    gear = {(r["equipment"], r["bar"]) for r in bookings.values() if r.get("equipment")}
    pending: dict[int, list[tuple[Record, Record, list[CoverNote], str]]] = defaultdict(list)
    endings: dict[tuple[str, str, int], tuple[Record, dict[int, int]]] = {}
    for row in rows:
        phrase = phrases[row["phrase"]]
        if row["status"] == "assigned" or not additional_source(phrase, share_layers=share_layers):
            continue
        if not any(phrase["cells"] or []):
            if row["status"] == "missing_evidence":
                row["cover_role"] = "unresolved sound"
            continue
        events = note_events(phrase)
        role = function(phrase, events, clock.steps)
        row["cover_role"] = role
        pending[row["bar"]].append((row, phrase, events, role))
    for bar, group in sorted(pending.items()):
        duration = sum(clock.cell_lengths[bar - 1])
        for row, phrase, events, role in sorted(
            group,
            key=lambda item: (
                item[1]["required"],
                item[3] in {"lead line", "counter-melody", "riff"},
                item[1].get("importance", 1),
                len(item[2]),
            ),
            reverse=True,
        ):
            best = None
            rank = (-1, -1, -1, -1, -1)
            available: set[str] = set()
            for player in roster:
                occupied = bookings.get((player.name, bar))
                for setup in player.setups:
                    if not supports_cover(phrase, setup):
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
                    sound = suggested_sound(phrase, role, setup.instrument, occupied is not None)
                    if (
                        setup.instrument == "synth"
                        and occupied
                        and occupied.get("cover_sound") != sound
                    ):
                        # One synth patch, not an undeclared split or layer.
                        continue
                    result = reduce_into(events, setup, occupied, len(phrase["cells"]), duration)
                    if not result:
                        continue
                    available.add(player.name)
                    value = (
                        result.melody,
                        result.matched,
                        fit(role, setup.instrument, sound),
                        int((phrase["instrument"], player.name, bar - 1) in endings),
                        int(occupied is None),
                    )
                    if value > rank:
                        rank = value
                        best = player, setup, occupied, result, sound
            row["available_players"] = sorted(available)
            if best is None:
                row["reason"] = "Non-band source exceeds available live instrument capacity."
                row["status"] = "player_busy"
                continue
            player, setup, occupied, result, sound = best
            # A covered sustain can tie across a bar only if both the physical anchor
            # and its original hand/string position remain the same.
            previous = endings.get((phrase["instrument"], player.name, bar - 1))
            anchor = occupied or row
            for original, pitch in result.carried.items():
                tied = False
                if previous and previous[1].get(original) == pitch:
                    prior = previous[0]
                    prior_staff = prior.get("cover_performance", prior)
                    current = result.physical
                    if (
                        prior["instrument"] == setup.instrument
                        and prior["_setup_index"] == setup.index
                        and prior["source_instrument"] == anchor["source_instrument"]
                        and prior["base_role"] == anchor["base_role"]
                        and positions(prior_staff["cells"][-1], prior_staff["technique"][-1]).get(
                            pitch
                        )
                        == positions(current["cells"][0], current["technique"][0]).get(pitch)
                    ):
                        result.holds[0].append(pitch)
                        result.physical["continuations"][0].append(pitch)
                        tied = True
                if (
                    not tied
                    and "held note rearticulated on entering the cover part" not in result.changes
                ):
                    result.changes.append("held note rearticulated on entering the cover part")
            row.update(
                status="assigned",
                player=player.name,
                owner=player.name,
                instrument=setup.instrument,
                equipment=setup.equipment,
                _setup_index=setup.index,
                available_effects=sorted(setup.effects),
                processor=setup.processor,
                player_level=setup.level,
                cells=result.cells,
                continuations=result.holds,
                technique=result.shapes,
                changes=result.changes,
                cover_sound=sound,
                reason="Playable non-band cover; original source remains independently attributed.",
            )
            if occupied:
                # Keep the original ledger row intact. All renderers consume the same combined staff.
                members = occupied.setdefault("shared_cover", [occupied["phrase"]])
                members.append(row["phrase"])
                row["shared_cover"] = members
                occupied["cover_performance"] = {
                    key: result.physical[key] for key in ("cells", "continuations", "technique")
                }
            else:
                bookings[player.name, bar] = row
                if setup.equipment:
                    gear.add((setup.equipment, bar))
            endings[phrase["instrument"], player.name, bar] = (anchor, result.ending)
