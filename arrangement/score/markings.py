"""Ground rehearsal markings in supplied score data or labeled acoustic estimates."""

import re
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass

from arrangement.domain import Record, label
from arrangement.score.clock import ScoreClock


@dataclass(frozen=True)
class ChordMark:
    step: int
    symbol: str
    estimated: bool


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


class ScoreMarkings:
    def __init__(self, source: Record, clock: ScoreClock) -> None:
        count = len(clock.cell_lengths)
        self.key = source.get("key") or source.get("key_candidate")
        self.key_estimated = not source.get("key")
        if self.key is not None and (not isinstance(self.key, str) or not key_signature(self.key)):
            raise ValueError("Expected a key name such as Bb minor or F# major")
        self.key_changes: dict[int, str | None] = {1: self.key} if self.key else {}
        regions = source.get("local_key_candidates", [])
        if self.key_estimated and regions:
            local = {
                bar: region["name"]
                for region in regions
                for bar in range(region["start_bar"], region["end_bar"] + 1)
            }
            self.key_changes = {
                bar: local.get(bar)
                for bar in range(1, count + 1)
                if local.get(bar) != local.get(bar - 1)
            }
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
            self.chords[bar].append(ChordMark(step, chord["symbol"], False))

        supplied = set(by_bar)
        for chord in source.get("ensemble_chord_candidates", []):
            bar = chord["bar"]
            if bar in supplied or chord["through_bar"] in supplied:
                continue
            self.chords[bar].append(ChordMark(chord["step"], chord["symbol"], True))
            by_bar.update(range(bar, chord["through_bar"] + 1))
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
                self.chords[bar].append(ChordMark(step, next(iter(symbols)), True))

    def key_label(self, bar: int) -> str | None:
        if bar not in self.key_changes:
            return None
        key = self.key_changes[bar]
        if key is None:
            return "Local key uncertain"
        return ("Estimated key: " if self.key_estimated else "Key: ") + key
