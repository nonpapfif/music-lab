"""Exercise the keyboard export with known hand assignments."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from xml.etree import ElementTree

from musiccopy.transcription.audio_worker import engrave


def engrave_section(folder: Path, events: list[dict]) -> ElementTree.Element:
    folder.mkdir()
    (folder / "section-01.json").write_text(
        json.dumps(
            {
                "bpm": 120,
                "meter": "4/4",
                "source_offset_seconds": 0,
                "events": events,
            }
        )
    )
    target = folder / "score.musicxml"
    engrave(folder, target)
    return ElementTree.parse(target).getroot()


def check_case(
    folder: Path, events: list[dict], right: list[tuple], left: list[tuple]
) -> list[str]:
    score = engrave_section(folder, events)
    parts = score.findall("part")
    if len(parts) != 1 or parts[0].findtext("measure/attributes/staves") != "2":
        return ["Expected one keyboard part with two aligned staves"]

    problems = []
    notes = parts[0].findall("measure/note")
    for number, expected in [("1", right), ("2", left)]:
        actual = [
            (note.findtext("pitch/step"), note.findtext("pitch/octave"))
            for note in notes
            if note.findtext("staff") == number and note.find("pitch") is not None
        ]
        if actual != expected:
            problems.append(f"Staff {number} pitches {actual!r} differ from {expected!r}")
        if not expected and not any(
            note.findtext("staff") == number and note.find("rest") is not None for note in notes
        ):
            problems.append(f"Unused staff {number} has no rest")
    return problems


def main() -> int:
    with tempfile.TemporaryDirectory() as scratch:
        base = Path(scratch)
        (base / "both").mkdir()
        (base / "right").mkdir()
        results = {
            "crossed_registers": check_case(
                base / "both" / "keyboard",
                [
                    {"hand": "right", "start_beat": 0, "duration_beats": 4, "pitches": [55]},
                    {"hand": "left", "start_beat": 0, "duration_beats": 4, "pitches": [67]},
                ],
                [("G", "3")],
                [("G", "4")],
            ),
            "idle_left_hand": check_case(
                base / "right" / "keyboard",
                [
                    {
                        "hand": "right",
                        "start_beat": 0,
                        "duration_beats": 4,
                        "pitches": [60, 64, 67],
                    },
                ],
                [("C", "4"), ("E", "4"), ("G", "4")],
                [],
            ),
        }
    print(json.dumps(results, sort_keys=True))
    return int(any(results.values()))


if __name__ == "__main__":
    sys.exit(main())
