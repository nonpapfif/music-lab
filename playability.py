"""Instrument-specific voicing, fingering and skill adjustments."""

from dataclasses import dataclass

from arrangement_domain import Cells, InstrumentSetup, Performer, Record


def fret_assignment(
    notes: list[int], tuning: tuple[int, ...], span: int, fixed: dict[int, int] | None = None
) -> list[list[int]] | None:
    """Return distinct string/fret pairs in pitch order."""

    def place(
        index: int, used: set[int], shape: list[list[int]], ceiling: int
    ) -> list[list[int]] | None:
        if index == len(notes):
            return shape
        for string, open_note in enumerate(tuning):
            if fixed and notes[index] in fixed and fixed[notes[index]] != len(tuning) - string:
                continue
            fret = notes[index] - open_note
            if string in used or not 0 <= fret <= ceiling:
                continue
            frets = [f for _, f in shape if f] + ([fret] if fret else [])
            if frets and max(frets) - min(frets) > span:
                continue
            result = place(
                index + 1, used | {string}, [*shape, [len(tuning) - string, fret]], ceiling
            )
            if result is not None:
                return result
        return None

    if len(notes) > len(tuning):
        return None
    for ceiling in range(25):
        result = place(0, set(), [], ceiling)
        if result is not None:
            return result
    return None


def hand_split(
    notes: list[int], level: int, fixed: dict[int, int] | None = None
) -> list[list[int]] | None:
    ordered = sorted(notes)
    limit = 9 if level < 3 else 12
    preferred = sum(n < 60 for n in ordered)
    for split in sorted(range(len(notes) + 1), key=lambda n: abs(n - preferred)):
        hands = [ordered[:split], ordered[split:]]
        if fixed and any(n in fixed and fixed[n] != i for i, h in enumerate(hands) for n in h):
            continue
        if all(len(h) <= 5 and (not h or h[-1] - h[0] <= limit) for h in hands):
            return hands
    return None


def technique(notes: list[int], setup: InstrumentSetup) -> Record | None:
    instrument = setup.instrument
    if instrument in ("bass", "guitar"):
        tuning = (28, 33, 38, 43) if instrument == "bass" else (40, 45, 50, 55, 59, 64)
        shape = fret_assignment(notes, tuning, 3 if setup.level < 3 else 5)
        return {"string_fret": shape} if shape is not None else None
    if instrument in ("keys", "synth"):
        hands = hand_split(notes, setup.level)
        return {"hands": hands} if hands is not None else None
    if instrument == "vocals" and len(notes) > 1:
        return None
    return {}


SOURCE_FAMILIES = {
    "piano": "keys",
    "keyboard": "keys",
    "keyboards": "keys",
    "electric piano": "keys",
    "electric guitar": "guitar",
    "acoustic guitar": "guitar",
    "guitars": "guitar",
    "vocal": "vocals",
    "voice": "vocals",
    "lead vocals": "vocals",
    "bass guitar": "bass",
    "electric bass": "bass",
    "drum kit": "drums",
    "drum": "drums",
    "synthesizer": "synth",
    "synthesiser": "synth",
}


def source_family(instrument: object) -> str | None:
    if not isinstance(instrument, str):
        return None
    name = " ".join(instrument.lower().replace("_", " ").replace("-", " ").split())
    return SOURCE_FAMILIES.get(name, name)


@dataclass(frozen=True)
class Choice:
    player: str
    setup: InstrumentSetup
    cells: Cells
    technique: list[Record]
    changes: list[str]
    quality: int
    continuations: Cells


def realize(phrase: Record, player: Performer, setup: InstrumentSetup, steps: int) -> Choice | None:
    base_role = phrase.get("base_role", phrase["role"])
    if phrase["role"] not in setup.roles and base_role not in setup.roles:
        return None
    if (base_role == "drums") != (setup.instrument == "drums"):
        return None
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
        if lower_skill and steps > 1 and beat == last_attack_beat:
            kept = [n for n in notes if origins[n] <= held and n in cells[-1]]
            if kept != notes:
                changes.add("secondary attacks removed")
                notes = kept
        if lower_skill and index:
            notes = [n for n in notes if not origins[n] <= held or n in cells[-1]]
        limit = setup.polyphony
        if lower_skill and phrase["role"] == "harmony":
            limit = min(limit, 2)
        while len(notes) > limit or (shape := technique(notes, setup)) is None:
            if len(notes) <= 1 or not flexible:
                return None
            ordered = sorted(notes)
            drop = ordered[1] if len(notes) > 2 else ordered[0]
            notes.remove(drop)
            changes.add("chord reduced")
        realized_holds.append([n for n in notes if origins[n] <= held])
        if any(not origins[n] <= held for n in notes):
            last_attack_beat = beat
        cells.append(notes)
        shapes.append(shape)
    if not any(cells) or (lower_skill and not changes):
        return None
    quality = 5 * (source_family(phrase.get("instrument")) == setup.instrument) - 3 * len(changes)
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
    previous: dict[str, tuple[int, str, str, dict[int, int]]] = {}
    for row in rows:
        if row["status"] != "assigned":
            continue
        player, bar, instrument, role = (
            row["player"],
            row["bar"],
            row["instrument"],
            row.get("base_role") or row["role"],
        )
        prior_bar, prior_sound, prior_role, last = previous.get(player, (-1, "", "", {}))
        if prior_bar != bar - 1 or prior_sound != instrument or prior_role != role:
            last = {}
        for step, (notes, shape) in enumerate(zip(row["cells"], row["technique"])):
            holds = row["continuations"][step] if row["continuations"] else []
            fixed = {n: last[n] for n in holds if n in last}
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
        previous[player] = (bar, instrument, role, last)
