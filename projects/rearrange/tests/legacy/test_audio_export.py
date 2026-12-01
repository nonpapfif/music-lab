"""Verify the score exporter preserves the source timeline and selected artifacts."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch
from xml.etree import ElementTree

import mido
import music21
import pretty_midi
import soundfile

from musiccopy.transcription import audio_worker

GUITAR_TAB_EVENTS = [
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
]
BASS_TAB_EVENTS = [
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
]


class AudioExportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name) / "guitar"
        self.folder.mkdir()

    def require_lilypond(self) -> None:
        if not (audio_worker.assets_root() / "tools/lilypond/bin/lilypond").is_file():
            self.skipTest("LilyPond compiler required in the Music Copy assets directory")

    def section(
        self,
        name: str,
        offset: float,
        bpm: float = 120,
        duration: float | None = 1,
        events: list[dict[str, Any]] | None = None,
    ) -> None:
        if events is None:
            events = [
                {
                    "start_beat": 0,
                    "duration_beats": 1,
                    "hand": "single",
                    "pitches": [64],
                    "strings": [1],
                    "frets": [0],
                }
            ]
        section = {
            "bpm": bpm,
            "meter": "4/4",
            "source_offset_seconds": offset,
            "events": events,
        }
        if duration is not None:
            section["duration_seconds"] = duration
        (self.folder / name).write_text(json.dumps(section))

    def manifest(self, names: list[str], formats: list[str] | None = None) -> None:
        (self.folder / "score-manifest.json").write_text(
            json.dumps(
                {
                    "part": self.folder.name,
                    "sections": names,
                    "formats": formats or ["musicxml", "mid", "mp3"],
                }
            )
        )

    def render(self) -> music21.stream.Score:
        target = self.folder / "score.musicxml"
        audio_worker.engrave(self.folder, target)
        score = music21.converter.parse(target)
        assert isinstance(score, music21.stream.Score)
        return score

    def engrave_case(self, part: str, events: list[dict[str, Any]], formats: list[str]) -> Path:
        self.folder = Path(self.temp.name) / part
        self.folder.mkdir(exist_ok=True)
        name = "section-01.json"
        self.section(name, 0, duration=None, events=events)
        self.manifest([name], formats)
        target = self.folder / "score.musicxml"
        audio_worker.engrave(self.folder, target)
        return target

    def assert_keyboard_staves(
        self,
        events: list[dict[str, Any]],
        right: list[tuple[str, str]],
        left: list[tuple[str, str]],
    ) -> None:
        target = self.engrave_case("keyboard", events, ["musicxml"])
        parts = ElementTree.parse(target).getroot().findall("part")
        self.assertEqual(len(parts), 1)
        self.assertEqual(parts[0].findtext("measure/attributes/staves"), "2")
        notes = parts[0].findall("measure/note")
        for staff, expected in [("1", right), ("2", left)]:
            actual = [
                (note.findtext("pitch/step"), note.findtext("pitch/octave"))
                for note in notes
                if note.findtext("staff") == staff and note.find("pitch") is not None
            ]
            self.assertEqual(actual, expected, f"Staff {staff} pitches")
            if not expected:
                self.assertTrue(
                    any(
                        note.findtext("staff") == staff and note.find("rest") is not None
                        for note in notes
                    ),
                    f"Unused staff {staff} has no rest",
                )

    def test_keyboard_crossed_registers_follow_hand_assignment(self) -> None:
        self.assert_keyboard_staves(
            [
                {"hand": "right", "start_beat": 0, "duration_beats": 4, "pitches": [55]},
                {"hand": "left", "start_beat": 0, "duration_beats": 4, "pitches": [67]},
            ],
            [("G", "3")],
            [("G", "4")],
        )

    def test_keyboard_idle_left_hand_has_a_rest(self) -> None:
        self.assert_keyboard_staves(
            [{"hand": "right", "start_beat": 0, "duration_beats": 4, "pitches": [60, 64, 67]}],
            [("C", "4"), ("E", "4"), ("G", "4")],
            [],
        )

    def assert_tab_export(
        self,
        part: str,
        events: list[dict[str, Any]],
        expected: list[tuple[str, str, str, str, str, list[str]]],
    ) -> str:
        target = self.engrave_case(part, events, ["musicxml"])
        measures = ElementTree.parse(target).getroot().findall("part/measure")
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
        return (self.folder / "score.ly").read_text()

    def test_guitar_tab_chord_and_tied_unison(self) -> None:
        lily = self.assert_tab_export(
            "guitar",
            GUITAR_TAB_EVENTS,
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

    def test_bass_tab_four_string_tuning_and_tie(self) -> None:
        lily = self.assert_tab_export(
            "bass",
            BASS_TAB_EVENTS,
            [
                ("1", "E", "1", "4", "0", []),
                ("1", "G", "2", "2", "5", ["start"]),
                ("1", "G", "2", "2", "5", ["stop"]),
            ],
        )
        self.assertIn(r"\new TabStaff \with { stringTunings = #bass-tuning }", lily)
        self.assertIn(r"r4 <e,,\4>4 <g,\2>4~ <g,\2>16", lily)

    def test_tablature_pdfs(self) -> None:
        self.require_lilypond()
        for part, events in [("guitar", GUITAR_TAB_EVENTS), ("bass", BASS_TAB_EVENTS)]:
            with self.subTest(part=part):
                self.engrave_case(part, events, ["musicxml", "pdf"])
                self.assertTrue((self.folder / "score.pdf").read_bytes().startswith(b"%PDF"))

    def test_gaps_tempo_and_trailing_silence_share_one_timeline(self) -> None:
        self.section("section-0000.json", 0)
        self.section("section-0020.json", 20, bpm=60, duration=3)
        self.manifest(["section-0000.json", "section-0020.json"])
        score = self.render()
        notes = [
            entry
            for entry in score.flatten().secondsMap
            if isinstance(entry["element"], music21.note.Note)
        ]
        self.assertEqual([entry["offsetSeconds"] for entry in notes], [0, 20])
        midi = pretty_midi.PrettyMIDI(self.folder / "guide.mid")
        starts = [n.start for instrument in midi.instruments for n in instrument.notes]
        self.assertEqual([round(time, 7) for time in starts], [0, 20])
        file = mido.MidiFile(self.folder / "guide.mid")
        tempo_track, note_track = file.tracks
        ticks_per_beat = file.ticks_per_beat
        self.assertEqual(
            [int(entry["element"].getOffsetInHierarchy(score)) for entry in notes], [0, 40]
        )
        self.assertEqual(
            [
                (message.time, message.tempo)
                for message in tempo_track
                if message.type == "set_tempo"
            ],
            [(0, 500000), (40 * ticks_per_beat, 1000000)],
        )
        tick = 0
        attacks = []
        for message in note_track:
            tick += message.time
            if message.type == "note_on":
                attacks.append(tick)
        self.assertEqual(attacks, [0, 40 * ticks_per_beat])
        self.assertEqual(tick, 43 * ticks_per_beat)
        self.assertAlmostEqual(soundfile.info(self.folder / "guide.wav").duration, 23)

    def test_initial_offset_uses_first_tempo(self) -> None:
        self.section("section-0002.json", 2, bpm=60)
        self.manifest(["section-0002.json"])
        score = self.render()
        notes = [
            entry
            for entry in score.flatten().secondsMap
            if isinstance(entry["element"], music21.note.Note)
        ]
        self.assertEqual(notes[0]["offsetSeconds"], 2)
        self.assertIn(r"\tempo 4 = 60 r2", (self.folder / "score.ly").read_text())
        midi = mido.MidiFile(self.folder / "guide.mid")
        self.assertEqual(midi.tracks[1][0].time, 2 * midi.ticks_per_beat)

    def test_fractional_tempo_pdf(self) -> None:
        self.require_lilypond()
        self.section("section-0000.json", 0, bpm=161.4990234375, duration=60 / 161.4990234375)
        self.manifest(["section-0000.json"], ["musicxml", "pdf", "mid"])
        self.render()
        self.assertTrue((self.folder / "score.pdf").read_bytes().startswith(b"%PDF"))
        midi = pretty_midi.PrettyMIDI(self.folder / "guide.mid")
        self.assertAlmostEqual(midi.instruments[0].notes[0].end, 60 / 161.4990234375, places=6)

    def test_dense_pdf_wraps_at_measures_with_real_note_values(self) -> None:
        self.require_lilypond()
        events = [
            {
                "start_beat": index / 4,
                "duration_beats": 1 / 4,
                "hand": "single",
                "pitches": [64 + index % 4],
                "strings": [1],
                "frets": [index % 4],
            }
            for index in range(80)
        ]
        self.section("section-0000.json", 0, bpm=150, duration=8, events=events)
        self.manifest(["section-0000.json"], ["musicxml", "pdf", "mid"])
        original_run = subprocess.run
        compiler_output = []

        def capture_compiler(
            args: list[str],
            **kwargs: Any,
        ) -> subprocess.CompletedProcess[str]:
            if "lilypond" in args[0]:
                kwargs |= {"capture_output": True, "text": True}
            result = original_run(args, **kwargs)
            if "lilypond" in args[0]:
                compiler_output.append(result.stderr)
            return result

        with patch.object(audio_worker.subprocess, "run", side_effect=capture_compiler):
            score = self.render()
        self.assertEqual(len(score.flatten().notes), 80)
        self.assertTrue((self.folder / "score.pdf").read_bytes().startswith(b"%PDF"))
        self.assertEqual(len(compiler_output), 1)
        for warning in ("overfull", "cannot find line breaking", "programming error"):
            self.assertNotIn(warning, compiler_output[0].lower())
        lily = (self.folder / "score.ly").read_text()
        self.assertIn(r"<e'\1>16", lily)
        self.assertNotIn("cadenza", lily)

    def test_legacy_triplet_gap_keeps_absolute_attacks_and_pdf(self) -> None:
        self.require_lilypond()
        self.section("section-0000.json", 0, bpm=107)
        self.section("section-0020.json", 20, bpm=107)
        for path in self.folder.glob("section-*.json"):
            section = json.loads(path.read_text())
            del section["duration_seconds"]
            path.write_text(json.dumps(section))
        score = self.render()
        notes = [
            entry
            for entry in score.flatten().secondsMap
            if isinstance(entry["element"], music21.note.Note)
        ]
        self.assertAlmostEqual(notes[0]["offsetSeconds"], 0)
        self.assertAlmostEqual(notes[1]["offsetSeconds"], 20)
        midi = pretty_midi.PrettyMIDI(self.folder / "guide.mid")
        self.assertEqual(len(midi.instruments[0].notes), 2)
        self.assertAlmostEqual(midi.instruments[0].notes[1].start, 20, delta=0.00002)
        self.assertTrue((self.folder / "score.pdf").read_bytes().startswith(b"%PDF"))
        self.assertIn("r16*44/3", (self.folder / "score.ly").read_text())

    def test_overlapping_keyboard_pitch_fails_before_outputs(self) -> None:
        self.folder = Path(self.temp.name) / "keyboard"
        self.folder.mkdir()
        events = [
            {"start_beat": 0, "duration_beats": 4, "hand": "right", "pitches": [60]},
            {"start_beat": 1, "duration_beats": 1, "hand": "right", "pitches": [60]},
        ]
        self.section("section-0000.json", 0, duration=2, events=events)
        self.manifest(["section-0000.json"])
        with self.assertRaisesRegex(ValueError, "Overlapping keyboard pitch"):
            self.render()
        self.assertFalse((self.folder / "score.musicxml").exists())
        self.assertFalse((self.folder / "guide.mid").exists())

    def test_off_grid_gap_rejected_before_outputs(self) -> None:
        self.section("section-0000.json", 0)
        self.section("section-0002.json", 2.013)
        self.manifest(["section-0000.json", "section-0002.json"])
        with self.assertRaisesRegex(ValueError, "shared notation grid"):
            self.render()
        self.assertFalse((self.folder / "score.musicxml").exists())
        self.assertFalse((self.folder / "guide.mid").exists())

    def test_invalid_tab_pitch_and_overlapping_strings(self) -> None:
        event = {
            "start_beat": 0,
            "duration_beats": 1,
            "hand": "single",
            "pitches": [64],
            "strings": [1],
            "frets": [0],
        }
        self.section("section-0000.json", 0, events=[event | {"frets": [1]}])
        self.manifest(["section-0000.json"])
        with self.assertRaisesRegex(ValueError, "TAB pitch mismatch"):
            self.render()
        self.section(
            "section-0000.json",
            0,
            events=[
                event,
                event | {"start_beat": 0.5, "pitches": [65], "frets": [1]},
            ],
        )
        with self.assertRaisesRegex(ValueError, "Overlapping TAB notes"):
            self.render()

    def test_manifest_excludes_stale_sections(self) -> None:
        self.section("section-0000.json", 0)
        self.section("section-0040.json", 40)
        self.manifest(["section-0000.json"])
        score = self.render()
        self.assertEqual(len(score.flatten().notes), 1)

    def test_nonkeyboard_hand_is_rejected(self) -> None:
        self.section(
            "section-0000.json",
            0,
            events=[
                {
                    "start_beat": 0,
                    "duration_beats": 1,
                    "hand": "left",
                    "pitches": [64],
                    "strings": [1],
                    "frets": [0],
                }
            ],
        )
        self.manifest(["section-0000.json"])
        with self.assertRaisesRegex(ValueError, "hand"):
            self.render()

    def test_missing_pdf_compiler_is_explicit(self) -> None:
        self.section("section-0000.json", 0)
        self.manifest(["section-0000.json"], ["pdf"])
        with (
            patch.object(audio_worker, "assets_root", return_value=Path(self.temp.name)),
            self.assertRaisesRegex(ValueError, "LilyPond"),
        ):
            self.render()

    def test_invalid_tempo_is_rejected(self) -> None:
        self.section("section-0000.json", 0, bpm=0)
        self.manifest(["section-0000.json"])
        with self.assertRaisesRegex(ValueError, "tempo"):
            self.render()

    def test_keyboard_held_notes_keep_independent_durations(self) -> None:
        self.require_lilypond()
        self.folder = Path(self.temp.name) / "keyboard"
        self.folder.mkdir()
        events = [
            {"start_beat": 0, "duration_beats": 4, "hand": "right", "pitches": [60]},
            {"start_beat": 1, "duration_beats": 1, "hand": "right", "pitches": [64]},
        ]
        self.section("section-0000.json", 0, duration=2, events=events)
        self.manifest(["section-0000.json"], ["musicxml", "pdf", "mid", "mp3"])
        score = self.render()
        actual = []
        for note in score.parts[0].flatten().notes:
            assert isinstance(note, music21.note.Note)
            actual.append((note.pitch.midi, float(note.offset), float(note.duration.quarterLength)))
        self.assertCountEqual(actual, [(60, 0, 4), (64, 1, 1)])
        self.assertTrue((self.folder / "score.pdf").read_bytes().startswith(b"%PDF"))
        midi = pretty_midi.PrettyMIDI(self.folder / "guide.mid")
        self.assertEqual(
            [(n.pitch, n.start, n.end) for i in midi.instruments for n in i.notes],
            [(64, 0.5, 1), (60, 0, 2)],
        )
        self.assertIn("<< {", (self.folder / "score.ly").read_text())


if __name__ == "__main__":
    unittest.main()
