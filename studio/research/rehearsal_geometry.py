"""Screen generated rehearsal parts for string and sounding-keyboard geometry."""

import argparse
import json
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from xml.etree import ElementTree as ET

from arrangement.domain import Record
from arrangement.playability import hand_split

PITCH_CLASS = dict(zip("CDEFGAB", (0, 2, 4, 5, 7, 9, 11)))


def grouped(path: Path) -> Iterator[tuple[str, int, list[ET.Element]]]:
    """Read onset groups on the shared MusicXML clock, including both staves."""
    for measure in ET.parse(path).findall("./part/measure"):
        position = previous = 0
        groups: dict[int, list[ET.Element]] = defaultdict(list)
        for item in measure:
            duration = int(item.findtext("duration", "0"))
            if item.tag == "backup":
                position -= duration
            elif item.tag == "forward":
                position += duration
            elif item.tag == "note":
                if item.find("chord") is None:
                    previous, position = position, position + duration
                if item.find("pitch") is not None:
                    groups[previous].append(item)
        for tick, notes in sorted(groups.items()):
            yield measure.attrib["number"], tick, notes


def pitch(note: ET.Element) -> int:
    return (
        12 * (1 + int(note.findtext("pitch/octave", "0")))
        + PITCH_CLASS[note.findtext("pitch/step", "")]
        + int(note.findtext("pitch/alter", "0"))
    )


def keyboard_geometry(path: Path) -> Record:
    """Screen sounding keys at every written onset, not just newly started notes.

    Generated scores split cross-bar holds into tied segments. Within each measure,
    use half-open sounding intervals so a note ending at a new attack is released.
    A doubled pitch uses one physical key, even when written in both staves.
    """
    active: list[tuple[int, int]] = []
    previous_bar = None
    onset_groups = onset_over6 = max_keys = max_span = 0
    over6 = []
    over_span = []
    unplayable = []
    for bar, tick, notes in grouped(path):
        if bar != previous_bar:
            active = []
        active = [(end, value) for end, value in active if end > tick]
        active.extend(
            (tick + duration, pitch(note))
            for note in notes
            if (duration := int(note.findtext("duration", "0"))) > 0
        )
        values = sorted({value for _, value in active})
        previous_bar = bar
        onset_groups += 1
        onset_over6 += int(len({pitch(n) for n in notes}) > 6)
        if not values:
            continue
        span = values[-1] - values[0]
        max_keys = max(max_keys, len(values))
        max_span = max(max_span, span)
        location = {"bar": bar, "offset": tick, "pitches": values}
        if len(values) > 6:
            over6.append(location)
        if span > 36:
            over_span.append(location)
        if hand_split(values, 3) is None:
            unplayable.append(location)
    return {
        "onset_groups": onset_groups,
        "groups_over_6_onset_pitches": onset_over6,
        "groups_over_6_pitched_notes": len(over6),
        "groups_over_36_semitones": len(over_span),
        "groups_unplayable_two_hands": len(unplayable),
        "max_sounding_pitches": max_keys,
        "max_sounding_span": max_span,
        "over_6_examples": over6[:10],
        "over_span_examples": over_span[:10],
        "two_hand_examples": unplayable[:10],
    }


def score_geometry(guitar: Path, bass: Path, keys: Path) -> Record:
    """Preserve the Group A checklist's fretting fields and correct its keys screen."""
    result: Record = {}
    for instrument, path in (("guitar", guitar), ("bass", bass)):
        rows = list(grouped(path))
        spans = []
        for bar, tick, notes in rows:
            frets = [int(n.findtext("notations/technical/fret", "0")) for n in notes]
            fretted = [fret for fret in frets if fret > 0]
            if fretted and max(fretted) - min(fretted) > 2:
                spans.append({"bar": bar, "offset": tick, "frets": frets})
        result[instrument] = {
            "onset_groups": len(rows),
            "groups_wider_than_2_frets": len(spans),
            "examples": spans[:10],
        }
    result["keys"] = keyboard_geometry(keys)
    return result


def review(package: Path) -> Record:
    parts = package / "parts"
    return score_geometry(
        parts / "guitar-keys.tab.musicxml",
        parts / "bass.tab.musicxml",
        parts / "keys.musicxml",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path, help="Group A rehearsal directory")
    args = parser.parse_args()
    print(json.dumps(review(args.package), indent=2))


if __name__ == "__main__":
    main()
