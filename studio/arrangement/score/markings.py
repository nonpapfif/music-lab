"""Ground rehearsal markings in supplied score data or labeled acoustic estimates."""

import json
import re
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from arrangement.domain import Record, label
from arrangement.score.clock import ScoreClock

NATURAL_PITCH = dict(zip("CDEFGAB", (0, 2, 4, 5, 7, 9, 11)))
ACCIDENTAL = {"#": 1, "b": -1, "": 0}
SHARP_ORDER = "FCGDAEB"
SHARP_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
FLAT_NAMES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")


@dataclass(frozen=True)
class ChordMark:
    step: int
    symbol: str
    estimated: bool
    provenance: str


def key_signature(name: str) -> tuple[int, str] | None:
    match = re.fullmatch(r"([A-G])([#b]?) (major|minor)", name)
    if not match:
        return None
    step, alter, mode = match.groups()
    fifths = {"C": 0, "D": 2, "E": 4, "F": -1, "G": 1, "A": 3, "B": 5}[step]
    fifths += {"#": 7, "b": -7, "": 0}[alter] - (3 if mode == "minor" else 0)
    if abs(fifths) > 7:
        fifths += -12 if fifths > 0 else 12
    return fifths, mode


def _pitch_class(note: str) -> int:
    return (NATURAL_PITCH[note[0]] + ACCIDENTAL[note[1:]]) % 12


def _key_accidentals(fifths: int) -> dict[str, str]:
    if fifths > 0:
        return dict.fromkeys(SHARP_ORDER[:fifths], "#")
    return dict.fromkeys(SHARP_ORDER[::-1][:-fifths], "b")


def _printed_key(name: str) -> str:
    signature = key_signature(name)
    if signature is None:
        return name
    fifths, mode = signature
    start = SHARP_ORDER.index("C" if mode == "major" else "A")
    tonic = SHARP_ORDER[(start + fifths) % len(SHARP_ORDER)]
    return f"{tonic}{_key_accidentals(fifths).get(tonic, '')} {mode}"


def _key_spellings(key: str | None) -> dict[int, str]:
    if not key:
        return {}
    signature = key_signature(key)
    if signature is None:
        return {}
    fifths, _ = signature
    names: dict[int, str] = {}
    if fifths > 0:
        names = dict(enumerate(SHARP_NAMES))
    elif fifths < 0:
        names = dict(enumerate(FLAT_NAMES))
    accidentals = _key_accidentals(fifths)
    for letter in NATURAL_PITCH:
        note = letter + accidentals.get(letter, "")
        names[_pitch_class(note)] = note
    return names


def _spell_chord(symbol: str, names: dict[int, str]) -> str:
    if not names:
        return symbol
    match = re.fullmatch(r"([A-G][#b]?)([^/]*)(?:/([A-G][#b]?))?", symbol)
    if not match:
        return symbol
    root, quality, bass = match.groups()
    name = names.get(_pitch_class(root), root) + quality
    if bass:
        name += "/" + names.get(_pitch_class(bass), bass)
    return name


class ScoreMarkings:
    def __init__(self, source: Record, clock: ScoreClock) -> None:
        count = len(clock.cell_lengths)
        self.key = source.get("key") or source.get("key_candidate")
        self.key_estimated = not source.get("key")
        if self.key is not None and (not isinstance(self.key, str) or not key_signature(self.key)):
            raise ValueError("Expected a key name such as Bb minor or F# major")
        self.key_changes: dict[int, str | None] = {1: self.key} if self.key else {}
        regions = source.get("local_key_candidates", [])
        if self.key_estimated:
            local = {
                bar: region["name"]
                for region in regions
                for bar in range(region["start_bar"], region["end_bar"] + 1)
            }
            self.key_changes = {}
            previous_key: tuple[int, str] | str | None = None
            start_bar = 1
            regional_spelling = False
            for bar in range(1, count + 1):
                effective = local.get(bar, self.key)
                signature = key_signature(effective) if effective else None
                identity = (signature[0] % 12, signature[1]) if signature else effective
                printed = _printed_key(effective) if effective else None
                if identity != previous_key:
                    start_bar = bar
                    regional_spelling = bar in local
                    self.key_changes[bar] = printed
                elif identity is not None and bar in local and not regional_spelling:
                    # One tonal region uses one spelling. Prefer the first regional
                    # estimate over a global enharmonic spelling without a new signature.
                    self.key_changes[start_bar] = printed
                    regional_spelling = True
                previous_key = identity
        self.sections: dict[int, list[str]] = defaultdict(list)
        for index, section in enumerate(source.get("sections", []), 1):
            bar = section["start_bar"]
            name = section["name"]
            if section.get("evidence"):
                text = (
                    ""
                    if re.fullmatch(r"Section \d+", name)
                    else " " + name.removesuffix(" candidate")
                )
                self.sections[bar].append(f"R{index}{text}?")
            else:
                self.sections[bar].append(f"R{index} {name}")
        for mark in source.get("roadmap", []):
            bar = mark.get("bar")
            if type(bar) is not int or not 1 <= bar <= count or not label(mark.get("label")):
                raise ValueError("Each roadmap mark needs an in-range bar and a label")
            self.sections[bar].append(mark["label"])
        self.fermatas: dict[int, set[int]] = defaultdict(set)
        for mark in source.get("fermatas", []):
            bar, step = mark.get("bar"), mark.get("step")
            if (
                type(bar) is not int
                or not 1 <= bar <= count
                or type(step) is not int
                or not 0 <= step < len(clock.cell_lengths[bar - 1])
            ):
                raise ValueError("Each ensemble fermata needs an in-range bar and grid step")
            self.fermatas[bar].add(step)
        self.chords: dict[int, list[ChordMark]] = defaultdict(list)
        by_bar: set[int] = set()
        for chord in source.get("chords", []):
            bar, step = chord.get("bar"), chord.get("step", 0)
            if (
                type(bar) is not int
                or not 1 <= bar <= count
                or type(step) is not int
                or not 0 <= step < len(clock.cell_lengths[bar - 1])
                or not label(chord.get("symbol"))
            ):
                raise ValueError("Each supplied chord needs a valid bar, grid step and symbol")
            by_bar.add(bar)
            self.chords[bar].append(ChordMark(step, chord["symbol"], False, "supplied"))

        spellings: dict[int, dict[int, str]] = {}
        active: dict[int, str] = {}
        for bar in range(1, count + 1):
            if bar in self.key_changes:
                active = _key_spellings(self.key_changes[bar])
            spellings[bar] = active

        supplied = set(by_bar)
        continuations: dict[tuple[int, int], tuple[int, str]] = {}
        for chord in source.get("ensemble_chord_candidates", []):
            bar, step, end = chord["bar"], chord["step"], chord["through_bar"]
            if bar in supplied or end in supplied:
                continue
            original = chord["symbol"]
            symbol = _spell_chord(original, spellings.get(bar, {}))
            self.chords[bar].append(ChordMark(step, symbol, True, "ensemble"))
            by_bar.update(range(bar, end + 1))
            prior = continuations.get((bar, step))
            if prior is None or end >= prior[0]:
                continuations[bar, step] = (end, original)

        starts = sorted(continuations)
        for bar in self.key_changes:
            if bar in supplied or (bar, 0) in continuations:
                continue
            previous = bisect_left(starts, (bar, 0)) - 1
            if previous < 0:
                continue
            end, original = continuations[starts[previous]]
            if bar > end:
                continue
            symbol = _spell_chord(original, spellings[bar])
            if symbol != _spell_chord(original, spellings[bar - 1]):
                self.chords[bar].insert(0, ChordMark(0, symbol, True, "ensemble (key respelling)"))

        # Per-stem triads can be passing notes. Print only unambiguous runs of at least a beat.
        if not source.get("chord_candidates"):
            return
        timeline = source.get("timeline")
        seconds = timeline[0]["start"] if timeline else 0.0
        boundaries = [seconds]
        positions = []
        for bar, lengths in enumerate(clock.cell_lengths, 1):
            for step, length in enumerate(lengths):
                positions.append((bar, step))
                boundaries.append(boundaries[-1] + length)
        cells: dict[int, set[str]] = defaultdict(set)

        def boundary(time: float) -> int:
            i = min(len(positions), bisect_left(boundaries, time))
            return i - 1 if i and time - boundaries[i - 1] < boundaries[i] - time else i

        for chord in source["chord_candidates"]:
            start, end = boundary(chord["start"]), boundary(chord["end"])
            for i in range(start, end):
                cells[i].add(chord["symbol"])
        i = 0
        while i < len(positions):
            start = i
            symbols = cells.get(i)
            i += 1
            if not symbols or len(symbols) != 1:
                continue
            bar, step = positions[start]
            while i < len(positions) and positions[i][0] == bar and cells.get(i) == symbols:
                i += 1
            if i - start >= clock.steps and bar not in by_bar:
                symbol = _spell_chord(next(iter(symbols)), spellings[bar])
                self.chords[bar].append(ChordMark(step, symbol, True, "per-stem"))

    def key_label(self, bar: int) -> str | None:
        if bar not in self.key_changes:
            return None
        key = self.key_changes[bar]
        if key is None:
            return "Local key uncertain"
        if not self.key_estimated:
            return "Key: " + key
        return "Estimated key: " + key


def chord_chart(source: Record) -> str:
    count = max(len(source.get("timeline", [])), max(p["bar"] for p in source["phrases"]))
    marks = ScoreMarkings(source, ScoreClock.from_source(source, count))
    lines = [
        "# Chord chart",
        "",
        (
            "Score-facing events, matching the score and machine cues. Grid steps are zero-based "
            "(cue steps are one-based). Estimates are not confirmed chords. "
            "A missing event does not establish a chord or its duration."
        ),
        "",
        "| Start bar | Grid step (zero-based) | Chord | Provenance |",
        "| --- | --- | --- | --- |",
    ]
    for bar in sorted(marks.chords):
        for chord in marks.chords[bar]:
            lines.append(f"| {bar} | {chord.step} | {chord.symbol} | {chord.provenance} |")
    return "\n".join(lines) + "\n"


def publish_score_chart(variant: Path, target: Path) -> None:
    """Publish the producer's score-facing chart; reconstruct only for legacy variants."""
    canonical = variant / "chord-chart.md"
    if canonical.is_file():
        target.write_bytes(canonical.read_bytes())
    else:
        target.write_text(chord_chart(json.loads((variant / "source.json").read_text())))
