"""Instrument-specific voicing, fingering and skill adjustments."""

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from math import isfinite

from acoustic import instruments
from acoustic.difficulty import attack_density_level
from acoustic.transcription_instruments import source_family as transcription_family
from arrangement.domain import Cells, InstrumentSetup, Performer, Record

SOURCE_FAMILIES = instruments.SOURCE_FAMILIES
source_family = instruments.source_family
source_name = instruments.source_name
MAX_HAND_NOTES = 5
BASS_DOUBLING_CEILING = 48


def allocation_family(instrument: object, share_layers: bool) -> str | None:
    if share_layers:
        family = transcription_family(instrument)
        if family in {"keys", "synth"}:
            return family
    return source_family(instrument)


def allocation_name(name: str, share_layers: bool) -> str:
    """Normalize keyboard aliases while retaining numbered source/player identity."""
    normalized = source_name(name)
    if share_layers:
        family = transcription_family(name)
        if family in {"keys", "synth"}:
            suffix = normalized.rsplit(" ", 1)[-1]
            return f"{family} {suffix}" if suffix.isdigit() else family
    return normalized


def fretting_fingers(shape: list[list[int]]) -> int:
    """Minimum positions with barres; a lower played fret interrupts the barre."""
    ordered = sorted(shape)
    count = 0
    for fret in {f for _, f in ordered if f > 0}:
        active = False
        for _, f in ordered:
            if f < fret:
                active = False
            elif f == fret and not active:
                count += 1
                active = True
    return count


def fret_assignment(
    notes: list[int],
    tuning: tuple[int, ...],
    span: int,
    fixed: dict[int, int] | None = None,
    *,
    max_fret: int = 24,
    max_fingers: int | None = None,
    near: int | None = None,
) -> list[list[int]] | None:
    """Return distinct string/fret pairs in pitch order."""

    found: list[list[list[int]]] = []

    def place(index: int, used: set[int], shape: list[list[int]]) -> None:
        if index == len(notes):
            if max_fingers is None or fretting_fingers(shape) <= max_fingers:
                found.append(shape)
            return
        for string, open_note in enumerate(tuning):
            if fixed and notes[index] in fixed and fixed[notes[index]] != len(tuning) - string:
                continue
            fret = notes[index] - open_note
            if string in used or not 0 <= fret <= max_fret:
                continue
            frets = [f for _, f in shape if f] + ([fret] if fret else [])
            if frets and max(frets) - min(frets) > span:
                continue
            place(index + 1, used | {string}, [*shape, [len(tuning) - string, fret]])

    if len(notes) > len(tuning):
        return None
    place(0, set(), [])

    def key(shape: list[list[int]]) -> tuple[bool, int, int]:
        frets = [f for _, f in shape if f] or [0]
        top = max(f for _, f in shape) if shape else 0
        if near is None:
            return False, 0, top
        return max(frets) - min(frets) > 2, abs(min(frets) - near), top

    return min(found, key=key, default=None)


def fretted_width(shape: list[list[int]]) -> int:
    frets = [f for _, f in shape if f]
    return max(frets) - min(frets) if frets else 0


def hand_span(level: int) -> int:
    return 9 if level < 3 else 12


def hand_split(
    notes: list[int], level: int, fixed: dict[int, int] | None = None
) -> list[list[int]] | None:
    ordered = sorted(notes)
    limit = hand_span(level)
    preferred = sum(n < 60 for n in ordered)
    for split in sorted(range(len(notes) + 1), key=lambda n: abs(n - preferred)):
        hands = [ordered[:split], ordered[split:]]
        if fixed and any(n in fixed and fixed[n] != i for i, h in enumerate(hands) for n in h):
            continue
        if all(len(h) <= MAX_HAND_NOTES and (not h or h[-1] - h[0] <= limit) for h in hands):
            return hands
    return None


def max_keyboard_notes(notes: list[int], level: int, max_key_span: int | None = None) -> int:
    """Largest subset that can fit two ordered hands under the existing shape constraints."""
    ordered = sorted(notes)
    if max_key_span is not None and ordered:
        # MiniFreak octave buttons shift the C-to-C keybed in whole octaves.
        return max(
            max_keyboard_notes([p for p in ordered if low <= p <= low + max_key_span], level)
            for low in {p // 12 * 12 for p in ordered}
        )
    span = hand_span(level)

    def one_hand_prefix(pitches: list[int]) -> list[int]:
        best = [0]
        start = 0
        for end, pitch in enumerate(pitches):
            while pitch - pitches[start] > span:
                start += 1
            best.append(max(best[-1], min(MAX_HAND_NOTES, end - start + 1)))
        return best

    left = one_hand_prefix(ordered)
    right = one_hand_prefix([-p for p in reversed(ordered)])[::-1]
    # Every legal split separates the two hands at one cut in pitch order.
    return max(a + b for a, b in zip(left, right))


def keybed_fits(notes: list[int], setup: InstrumentSetup) -> bool:
    if any(not setup.low <= n <= setup.high for n in notes):
        return False
    return (
        not notes
        or setup.max_key_span is None
        or max(notes) <= min(notes) // 12 * 12 + setup.max_key_span
    )


def keyboard_shape(
    notes: list[int], setup: InstrumentSetup, fixed: dict[int, int] | None = None
) -> list[list[int]] | None:
    if not keybed_fits(notes, setup):
        return None
    return hand_split(notes, setup.level, fixed)


def drum_limbs_fit(notes: set[int]) -> bool:
    kicks = notes & {35, 36}
    hands = notes - kicks - {44}
    return len(kicks) <= 1 and len(hands) <= 2 and not (46 in notes and notes & {42, 44})


def technique(notes: list[int], setup: InstrumentSetup) -> Record | None:
    instrument = setup.instrument
    if instrument == "drums":
        return {} if drum_limbs_fit(set(notes)) else None
    if instrument in ("bass", "guitar"):
        tuning = (28, 33, 38, 43) if instrument == "bass" else (40, 45, 50, 55, 59, 64)
        shape = fret_assignment(notes, tuning, 3 if setup.level < 3 else 5)
        return {"string_fret": shape} if shape is not None else None
    if instrument in ("keys", "synth"):
        hands = keyboard_shape(notes, setup)
        return {"hands": hands} if hands is not None else None
    if instrument == "vocals" and len(notes) > 1:
        return None
    return {}


@dataclass(frozen=True)
class Choice:
    player: str
    setup: InstrumentSetup
    cells: Cells
    technique: list[Record]
    changes: list[str]
    quality: int
    continuations: Cells


def sings_lead(phrase: Record, choice: Choice) -> bool:
    return (
        phrase.get("base_role", phrase["role"]) in {"melody", "hook"}
        and source_family(phrase.get("instrument")) == "vocals"
        and choice.setup.instrument == "vocals"
    )


def playable_guitar_pulse(phrase: Record, setup: InstrumentSetup) -> bool:
    """A chord or register difficulty rating does not establish excessive strum rate."""
    if (
        setup.instrument != "guitar"
        or setup.level < 3
        or source_family(phrase.get("instrument")) != "guitar"
        or phrase.get("base_role", phrase["role"]) != "pulse"
    ):
        return False
    return measured_attack_rate_fits(phrase, setup)


def measured_attack_rate_fits(phrase: Record, setup: InstrumentSetup) -> bool:
    if phrase.get("musician_edited_steps"):
        return False
    evidence = phrase.get("difficulty_evidence")
    if not isinstance(evidence, dict):
        return False
    attacks, rate = evidence.get("attacks"), evidence.get("attacks_per_second")
    return (
        type(attacks) is int
        and attacks >= 0
        and isinstance(rate, (int, float))
        and not isinstance(rate, bool)
        and isfinite(rate)
        and rate >= 0
        and attack_density_level(attacks, rate) <= setup.level
    )


def native_keyboard_source(phrase: Record, setup: InstrumentSetup) -> bool:
    """Recognize keyboard aliases without changing source identity or coverage policy."""
    return (
        setup.instrument in {"keys", "synth"}
        and transcription_family(phrase.get("instrument")) == setup.instrument
    )


def sustained_phrase(phrase: Record, steps: int) -> bool:
    """A mean sounding span of at least one beat suggests sustained texture."""
    held_cells = sum(map(len, phrase.get("continuations") or []))
    attacks = sum(map(len, phrase["cells"])) - held_cells
    return held_cells >= attacks * (steps - 1)


def realize(
    phrase: Record,
    player: Performer,
    setup: InstrumentSetup,
    steps: int,
    rests: set[int],
    *,
    share_layers: bool = False,
) -> Choice | None:
    base_role = phrase.get("base_role", phrase["role"])
    drum_role = base_role in {"drums", "percussion"}
    if not (
        phrase["role"] in setup.roles
        or base_role in setup.roles
        or (drum_role and "drums" in setup.roles)
    ):
        return None
    if drum_role != (setup.instrument == "drums"):
        return None
    family = allocation_family(phrase.get("instrument"), share_layers)
    if family == "vocals" and base_role == "backing" and setup.instrument != "vocals":
        return None
    native_keyboard = native_keyboard_source(phrase, setup)
    keyboard_protected = (
        native_keyboard and setup.level >= 3 and measured_attack_rate_fits(phrase, setup)
    )
    protected = (
        phrase["role"] == "hook"
        or drum_role
        or family == "vocals"
        or (base_role == "bass" and setup.level >= 3)
        or playable_guitar_pulse(phrase, setup)
        or (keyboard_protected and (setup.instrument == "keys" or sustained_phrase(phrase, steps)))
    )
    flexible = setup.simplify
    lower_skill = phrase["level"] > setup.level
    if lower_skill and not flexible:
        return None
    cells: Cells = []
    realized_holds: Cells = []
    shapes: list[Record] = []
    changes: set[str] = set()
    low, high = setup.low, setup.high
    last_attack_beat = -1
    for index, source_notes in enumerate(phrase["cells"]):
        notes: list[int] = []
        origins: dict[int, set[int]] = {}
        held = set(phrase["continuations"][index]) if phrase.get("continuations") else set()
        if index in rests and source_notes:
            changes.add("source instrument rest preserved")
            source_notes = []
        for source_note in source_notes:
            n = source_note
            if not low <= n <= high:
                if not flexible or setup.instrument == "drums":
                    return None
                pitches = [p for p in range(low, high + 1) if (p - n) % 12 == 0]
                if not pitches:
                    return None
                n = min(pitches, key=lambda p: abs(p - source_note))
                changes.add("octave displacement")
            origins.setdefault(n, set()).add(source_note)
            if n not in notes:
                notes.append(n)
        beat = index // steps
        if lower_skill and not protected and steps > 1 and beat == last_attack_beat:
            kept = [n for n in notes if origins[n] <= held and n in cells[-1]]
            if kept != notes:
                changes.add("secondary attacks removed")
                notes = kept
        if (lower_skill or rests) and index:
            notes = [n for n in notes if not origins[n] <= held or n in cells[-1]]
        limit = setup.polyphony
        if lower_skill and phrase["role"] == "harmony":
            limit = min(limit, 4 if keyboard_protected else 2)
        while len(notes) > limit or (shape := technique(notes, setup)) is None:
            if len(notes) <= 1 or not flexible:
                return None
            ordered = sorted(notes)
            if drum_role:
                drop = max(notes, key=lambda n: (n not in {35, 36, 38, 40}, n))
            elif base_role == "bass":
                drop = ordered[-1]
            elif native_keyboard:
                classes = Counter(n % 12 for n in ordered)
                root = ordered[0]
                third = any((n - root) % 12 in (3, 4) for n in ordered)
                drop = min(
                    ordered,
                    key=lambda n: (
                        # Do not sacrifice another playable voice by deleting the wrong octave.
                        -min(
                            limit,
                            max_keyboard_notes(
                                [p for p in ordered if p != n], setup.level, setup.max_key_span
                            ),
                        ),
                        classes[n % 12] == 1,
                        index > 0 and n in cells[-1] and origins[n] <= held,
                        n in origins[n],
                        n == ordered[-1],
                        not (third and (n - root) % 12 == 7),
                        n == root,
                        n,
                    ),
                )
            else:
                drop = ordered[1] if len(notes) > 2 else ordered[0]
            notes.remove(drop)
            changes.add("simultaneous drum hits reduced" if drum_role else "chord reduced")
        realized_holds.append([n for n in notes if origins[n] <= held])
        if any(not origins[n] <= held for n in notes):
            last_attack_beat = beat
        cells.append(notes)
        shapes.append(shape)
    if protected and lower_skill:
        changes.add("source rhythm retained above player level")
    elif keyboard_protected and lower_skill and not changes:
        changes.add("compact source voicing retained above player level")
    if not any(cells) or (lower_skill and not changes):
        return None
    native_fit = family == setup.instrument or (
        setup.instrument == "guitar" and transcription_family(phrase.get("instrument")) == "guitar"
    )
    quality = 5 * native_fit - 3 * len(changes)
    if allocation_name(str(phrase.get("instrument") or ""), share_layers) == allocation_name(
        player.name, share_layers
    ):
        quality += 2
    if (
        base_role == "melody"
        and source_family(phrase.get("instrument")) == setup.instrument == "vocals"
    ):
        quality += 8
    if phrase["role"] == "backing" and setup.instrument == "vocals":
        quality += 2
    return Choice(player.name, setup, cells, shapes, sorted(changes), quality, realized_holds)


def maintain_holds(rows: list[Record]) -> None:
    """Keep held pitches on their original string or hand, or record an explicit new attack."""
    previous: dict[
        tuple[str, str | None, int], tuple[int, str, str, str | None, dict[int, int]]
    ] = {}
    for row in rows:
        if row["status"] != "assigned":
            continue
        player, bar, instrument, role = (
            row["player"],
            row["bar"],
            row["instrument"],
            row.get("base_role") or row["role"],
        )
        source = row.get("source_instrument")
        staff = (player, source if instrument == "drums" else None, row["_setup_index"])
        prior_bar, prior_sound, prior_role, prior_source, last = previous.get(
            staff, (-1, "", "", None, {})
        )
        if (
            prior_bar != bar - 1
            or prior_sound != instrument
            or prior_role != role
            or source != prior_source
        ):
            last = {}
        for step, (notes, shape) in enumerate(zip(row["cells"], row["technique"])):
            holds = row["continuations"][step] if row["continuations"] else []
            if any(n not in last for n in holds):
                holds[:] = [n for n in holds if n in last]
                change = "held note rearticulated on entering the part"
                if change not in row["changes"]:
                    row["changes"].append(change)
            fixed = {n: last[n] for n in holds}
            if "string_fret" in shape:
                tuning = (28, 33, 38, 43) if instrument == "bass" else (40, 45, 50, 55, 59, 64)
                if fixed:
                    fingers = fret_assignment(
                        notes, tuning, 3 if row["player_level"] < 3 else 5, fixed
                    )
                    if fingers is not None:
                        shape["string_fret"] = fingers
                positions = {n: f[0] for n, f in zip(notes, shape["string_fret"])}
            elif "hands" in shape:
                if fixed:
                    hands = hand_split(notes, row["player_level"], fixed)
                    if hands is not None:
                        shape["hands"] = hands
                positions = {n: i for i, hand in enumerate(shape["hands"]) for n in hand}
            else:
                positions = dict.fromkeys(notes, 0)
            moved = [n for n, pos in fixed.items() if positions[n] != pos]
            for n in moved:
                holds.remove(n)
            if moved and "held note rearticulated for a position change" not in row["changes"]:
                row["changes"].append("held note rearticulated for a position change")
            last = positions
        previous[staff] = (bar, instrument, role, source, last)


def free_cells(rows: list[Record]) -> Iterator[tuple[Record, list[int], Record]]:
    staves = [
        (row, part)
        for row in rows
        if row["status"] == "assigned"
        for part in (row, row.get("cover_performance"), row.get("layer_performance"))
        if part and part.get("cells") and part.get("technique")
    ]
    held = {
        (row["player"], row["bar"]) for row, part in staves if (part["continuations"] or [[]])[0]
    }
    for row, part in staves:
        holds = part["continuations"] or [[] for _ in part["cells"]]
        tail = (row["player"], row["bar"] + 1) in held
        for i, (cell, shape) in enumerate(zip(part["cells"], part["technique"])):
            following = holds[i + 1] if i + 1 < len(holds) else tail
            if cell and not holds[i] and not following:
                yield row, cell, shape


def drop_bass_doubling(rows: list[Record]) -> None:
    sounding: dict[tuple[int, int], set[int]] = {}
    for row in rows:
        if row["status"] != "assigned" or row["instrument"] != "bass":
            continue
        part = row.get("layer_performance") or row.get("cover_performance") or row
        for step, cell in enumerate(part["cells"]):
            sounding.setdefault((row["bar"], step), set()).update(cell)
    if not sounding:
        return
    steps = {
        id(cell): (row["bar"], step)
        for row in rows
        if row["status"] == "assigned" and row["instrument"] in {"keys", "synth"}
        for part in (row, row.get("cover_performance"), row.get("layer_performance"))
        if part and part.get("cells")
        for step, cell in enumerate(part["cells"])
        if cell
    }
    for row, cell, shape in list(free_cells(rows)):
        if row["instrument"] not in {"keys", "synth"}:
            continue
        basses = sounding.get(steps[id(cell)], set())
        doubled = [
            n for n in cell if n < BASS_DOUBLING_CEILING and any((n - b) % 12 == 0 for b in basses)
        ]
        if not doubled or len(doubled) == len(cell):
            continue
        cell[:] = [n for n in cell if n not in doubled]
        if "hands" in shape:
            shape["hands"] = [[n for n in hand if n not in doubled] for hand in shape["hands"]]
        if "bass doubling removed" not in row["changes"]:
            row["changes"].append("bass doubling removed")


def tidy_shapes(rows: list[Record], setups: dict[tuple[str, int], InstrumentSetup]) -> None:
    for row, cell, shape in list(free_cells(rows)):
        if "hands" in shape:
            if len(cell) <= MAX_HAND_NOTES and max(cell) - min(cell) <= hand_span(
                row["player_level"]
            ):
                side = int(2 * sum(n >= 60 for n in cell) >= len(cell))
                shape["hands"] = [[], sorted(cell)] if side else [sorted(cell), []]
        elif row["instrument"] == "guitar" and fretted_width(shape.get("string_fret", [])) > 2:
            setup = setups[row["player"], row["_setup_index"]]
            frets = [f for _, f in shape["string_fret"] if f]
            better = fret_assignment(
                cell,
                (40, 45, 50, 55, 59, 64),
                3 if setup.level < 3 else 5,
                max_fret=setup.max_fret,
                max_fingers=4,
                near=min(frets),
            )
            moved = [f for _, f in better or [] if f]
            if better and fretted_width(better) <= 2 and abs(min(moved or [0]) - min(frets)) <= 4:
                shape["string_fret"] = better
