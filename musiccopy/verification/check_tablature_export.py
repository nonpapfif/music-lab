"""Exercise guitar and bass tablature through the normal engraving path."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

from musiccopy.transcription.audio_worker import engrave


class TablatureExportTest(unittest.TestCase):
    def check_part(self, part: str, events: list[dict], expected: list[tuple]) -> str:
        with tempfile.TemporaryDirectory() as scratch:
            folder = Path(scratch) / part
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
            root = ElementTree.parse(target).getroot()
            measures = root.findall("part/measure")
            actual = [
                (
                    measure.get("number"),
                    note.findtext("pitch/step"),
                    note.findtext("pitch/octave"),
                    note.findtext("notations/technical/string"),
                    note.findtext("notations/technical/fret"),
                    [tie.get("type") for tie in note.findall("tie")],
                )
                for measure in measures
                for note in measure.findall("note[pitch]")
            ]
            self.assertCountEqual(actual, expected)
            self.assertIsNotNone(measures[0].find("note/rest"))
            self.assertTrue((folder / "score.pdf").read_bytes().startswith(b"%PDF"))
            return (folder / "score.ly").read_text()

    def test_guitar_chord_and_tied_unison(self) -> None:
        lily = self.check_part(
            "guitar",
            [
                {
                    "hand": "single",
                    "start_beat": 0,
                    "duration_beats": 1,
                    "pitches": [64, 48, 60, 52, 55],
                    "strings": [1, 5, 2, 4, 3],
                    "frets": [0, 3, 1, 2, 0],
                },
                {
                    "hand": "single",
                    "start_beat": 3,
                    "duration_beats": 2,
                    "pitches": [59, 59],
                    "strings": [3, 2],
                    "frets": [4, 0],
                },
            ],
            [
                ("1", "C", "3", "5", "3", []),
                ("1", "E", "3", "4", "2", []),
                ("1", "G", "3", "3", "0", []),
                ("1", "C", "4", "2", "1", []),
                ("1", "E", "4", "1", "0", []),
                ("1", "B", "3", "3", "4", ["start"]),
                ("1", "B", "3", "2", "0", ["start"]),
                ("2", "B", "3", "3", "4", ["stop"]),
                ("2", "B", "3", "2", "0", ["stop"]),
            ],
        )
        self.assertIn(r"\new Staff", lily)
        self.assertIn(r"\new TabStaff \with { stringTunings = #guitar-tuning }", lily)
        self.assertIn(r"<e'\1 c\5 c'\2 e\4 g\3>4 r2 <b\3 b\2>4~ <b\3 b\2>4", lily)

    def test_bass_uses_four_string_tuning(self) -> None:
        lily = self.check_part(
            "bass",
            [
                {
                    "hand": "single",
                    "start_beat": 1,
                    "duration_beats": 1,
                    "pitches": [28],
                    "strings": [4],
                    "frets": [0],
                },
                {
                    "hand": "single",
                    "start_beat": 2,
                    "duration_beats": 1.25,
                    "pitches": [43],
                    "strings": [2],
                    "frets": [5],
                },
            ],
            [
                ("1", "E", "1", "4", "0", []),
                ("1", "G", "2", "2", "5", ["start"]),
                ("1", "G", "2", "2", "5", ["stop"]),
            ],
        )
        self.assertIn(r"\new TabStaff \with { stringTunings = #bass-tuning }", lily)
        self.assertIn(r"r4 <e,,\4>4 <g,\2>4~ <g,\2>16", lily)


if __name__ == "__main__":
    unittest.main()
