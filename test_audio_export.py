"""Verify the score exporter preserves the source timeline and selected artifacts."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import mido
import music21
import pretty_midi
import soundfile

sys.path.insert(0, str(Path(__file__).parent / 'scripts'))
import audio_worker


class AudioExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name) / 'guitar'
        self.folder.mkdir()

    def section(self, name, offset, bpm=120, duration=1, events=None):
        if events is None:
            events = [{'start_beat': 0, 'duration_beats': 1, 'hand': 'single',
                       'pitches': [64], 'strings': [1], 'frets': [0]}]
        (self.folder / name).write_text(json.dumps({
            'bpm': bpm, 'meter': '4/4', 'source_offset_seconds': offset,
            'duration_seconds': duration, 'events': events,
        }))

    def manifest(self, names, formats=None):
        (self.folder / 'score-manifest.json').write_text(json.dumps({
            'part': self.folder.name, 'sections': names,
            'formats': formats or ['musicxml', 'mid', 'mp3'],
        }))

    def render(self):
        target = self.folder / 'score.musicxml'
        audio_worker.engrave(self.folder, target)
        return music21.converter.parse(target)

    def test_gaps_tempo_and_trailing_silence_share_one_timeline(self):
        self.section('section-0000.json', 0)
        self.section('section-0020.json', 20, bpm=60, duration=3)
        self.manifest(['section-0000.json', 'section-0020.json'])
        score = self.render()
        notes = [entry for entry in score.flatten().secondsMap
                 if isinstance(entry['element'], music21.note.Note)]
        self.assertEqual([entry['offsetSeconds'] for entry in notes], [0, 20])
        midi = pretty_midi.PrettyMIDI(self.folder / 'guide.mid')
        starts = [n.start for instrument in midi.instruments for n in instrument.notes]
        self.assertEqual([round(time, 7) for time in starts], [0, 20])
        file = mido.MidiFile(self.folder / 'guide.mid')
        tempo_track, note_track = file.tracks
        ticks_per_beat = file.ticks_per_beat
        self.assertEqual([int(entry['element'].getOffsetInHierarchy(score))
                          for entry in notes], [0, 40])
        self.assertEqual([(message.time, message.tempo) for message in tempo_track
                          if message.type == 'set_tempo'], [(0, 500000),
                                                           (40 * ticks_per_beat, 1000000)])
        tick = 0
        attacks = []
        for message in note_track:
            tick += message.time
            if message.type == 'note_on':
                attacks.append(tick)
        self.assertEqual(attacks, [0, 40 * ticks_per_beat])
        self.assertEqual(tick, 43 * ticks_per_beat)
        self.assertAlmostEqual(soundfile.info(self.folder / 'guide.wav').duration, 23)

    def test_initial_offset_uses_first_tempo(self):
        self.section('section-0002.json', 2, bpm=60)
        self.manifest(['section-0002.json'])
        score = self.render()
        notes = [entry for entry in score.flatten().secondsMap
                 if isinstance(entry['element'], music21.note.Note)]
        self.assertEqual(notes[0]['offsetSeconds'], 2)
        self.assertIn(r'\tempo 4 = 60 r2', (self.folder / 'score.ly').read_text())
        midi = mido.MidiFile(self.folder / 'guide.mid')
        self.assertEqual(midi.tracks[1][0].time, 2 * midi.ticks_per_beat)

    def test_fractional_tempo_pdf(self):
        self.section('section-0000.json', 0, bpm=161.4990234375,
                     duration=60 / 161.4990234375)
        self.manifest(['section-0000.json'], ['musicxml', 'pdf', 'mid'])
        self.render()
        self.assertTrue((self.folder / 'score.pdf').read_bytes().startswith(b'%PDF'))
        midi = pretty_midi.PrettyMIDI(self.folder / 'guide.mid')
        self.assertAlmostEqual(midi.instruments[0].notes[0].end, 60 / 161.4990234375, places=6)

    def test_dense_pdf_wraps_at_measures_with_real_note_values(self):
        events = [{'start_beat': index / 4, 'duration_beats': 1 / 4,
                   'hand': 'single', 'pitches': [64 + index % 4],
                   'strings': [1], 'frets': [index % 4]} for index in range(80)]
        self.section('section-0000.json', 0, bpm=150, duration=8, events=events)
        self.manifest(['section-0000.json'], ['musicxml', 'pdf', 'mid'])
        original_run = subprocess.run
        compiler_output = []

        def capture_compiler(args, **kwargs):
            if 'lilypond' in args[0]:
                kwargs |= {'capture_output': True, 'text': True}
            result = original_run(args, **kwargs)
            if 'lilypond' in args[0]:
                compiler_output.append(result.stderr)
            return result

        with patch.object(audio_worker.subprocess, 'run', side_effect=capture_compiler):
            score = self.render()
        self.assertEqual(len(score.flatten().notes), 80)
        self.assertTrue((self.folder / 'score.pdf').read_bytes().startswith(b'%PDF'))
        self.assertEqual(len(compiler_output), 1)
        for warning in ('overfull', 'cannot find line breaking', 'programming error'):
            self.assertNotIn(warning, compiler_output[0].lower())
        lily = (self.folder / 'score.ly').read_text()
        self.assertIn(r"<e'\1>16", lily)
        self.assertNotIn('cadenza', lily)

    def test_legacy_triplet_gap_keeps_absolute_attacks_and_pdf(self):
        self.section('section-0000.json', 0, bpm=107)
        self.section('section-0020.json', 20, bpm=107)
        for path in self.folder.glob('section-*.json'):
            section = json.loads(path.read_text())
            del section['duration_seconds']
            path.write_text(json.dumps(section))
        score = self.render()
        notes = [entry for entry in score.flatten().secondsMap
                 if isinstance(entry['element'], music21.note.Note)]
        self.assertAlmostEqual(notes[0]['offsetSeconds'], 0)
        self.assertAlmostEqual(notes[1]['offsetSeconds'], 20)
        midi = pretty_midi.PrettyMIDI(self.folder / 'guide.mid')
        self.assertEqual(len(midi.instruments[0].notes), 2)
        self.assertAlmostEqual(midi.instruments[0].notes[1].start, 20, delta=0.00002)
        self.assertTrue((self.folder / 'score.pdf').read_bytes().startswith(b'%PDF'))
        self.assertIn('r16*44/3', (self.folder / 'score.ly').read_text())

    def test_overlapping_keyboard_pitch_fails_before_outputs(self):
        self.folder = Path(self.temp.name) / 'keyboard'
        self.folder.mkdir()
        events = [
            {'start_beat': 0, 'duration_beats': 4, 'hand': 'right', 'pitches': [60]},
            {'start_beat': 1, 'duration_beats': 1, 'hand': 'right', 'pitches': [60]},
        ]
        self.section('section-0000.json', 0, duration=2, events=events)
        self.manifest(['section-0000.json'])
        with self.assertRaisesRegex(ValueError, 'Overlapping keyboard pitch'):
            self.render()
        self.assertFalse((self.folder / 'score.musicxml').exists())
        self.assertFalse((self.folder / 'guide.mid').exists())

    def test_off_grid_gap_rejected_before_outputs(self):
        self.section('section-0000.json', 0)
        self.section('section-0002.json', 2.013)
        self.manifest(['section-0000.json', 'section-0002.json'])
        with self.assertRaisesRegex(ValueError, 'shared notation grid'):
            self.render()
        self.assertFalse((self.folder / 'score.musicxml').exists())
        self.assertFalse((self.folder / 'guide.mid').exists())

    def test_invalid_tab_pitch_and_overlapping_strings(self):
        event = {'start_beat': 0, 'duration_beats': 1, 'hand': 'single',
                 'pitches': [64], 'strings': [1], 'frets': [0]}
        self.section('section-0000.json', 0, events=[event | {'frets': [1]}])
        with self.assertRaisesRegex(ValueError, 'TAB pitch mismatch'):
            self.render()
        self.section('section-0000.json', 0, events=[
            event, event | {'start_beat': .5, 'pitches': [65], 'frets': [1]},
        ])
        with self.assertRaisesRegex(ValueError, 'Overlapping TAB notes'):
            self.render()

    def test_manifest_excludes_stale_sections(self):
        self.section('section-0000.json', 0)
        self.section('section-0040.json', 40)
        self.manifest(['section-0000.json'])
        score = self.render()
        self.assertEqual(len(score.flatten().notes), 1)

    def test_nonkeyboard_hand_is_rejected(self):
        self.section('section-0000.json', 0, events=[{
            'start_beat': 0, 'duration_beats': 1, 'hand': 'left',
            'pitches': [64], 'strings': [1], 'frets': [0],
        }])
        self.manifest(['section-0000.json'])
        with self.assertRaisesRegex(ValueError, 'hand'):
            self.render()

    def test_missing_pdf_compiler_is_explicit(self):
        self.section('section-0000.json', 0)
        self.manifest(['section-0000.json'], ['pdf'])
        with patch.object(audio_worker, 'ROOT', Path(self.temp.name)):
            with self.assertRaisesRegex(ValueError, 'LilyPond'):
                self.render()

    def test_invalid_tempo_is_rejected(self):
        self.section('section-0000.json', 0, bpm=0)
        self.manifest(['section-0000.json'])
        with self.assertRaisesRegex(ValueError, 'tempo'):
            self.render()

    def test_keyboard_held_notes_keep_independent_durations(self):
        self.folder = Path(self.temp.name) / 'keyboard'
        self.folder.mkdir()
        events = [
            {'start_beat': 0, 'duration_beats': 4, 'hand': 'right', 'pitches': [60]},
            {'start_beat': 1, 'duration_beats': 1, 'hand': 'right', 'pitches': [64]},
        ]
        self.section('section-0000.json', 0, duration=2, events=events)
        self.manifest(['section-0000.json'], ['musicxml', 'pdf', 'mid', 'mp3'])
        score = self.render()
        actual = [(n.pitch.midi, float(n.offset), float(n.duration.quarterLength))
                  for n in score.parts[0].flatten().notes]
        self.assertCountEqual(actual, [(60, 0, 4), (64, 1, 1)])
        self.assertTrue((self.folder / 'score.pdf').read_bytes().startswith(b'%PDF'))
        midi = pretty_midi.PrettyMIDI(self.folder / 'guide.mid')
        self.assertEqual([(n.pitch, n.start, n.end) for i in midi.instruments for n in i.notes],
                         [(64, .5, 1), (60, 0, 2)])
        self.assertIn('<< {', (self.folder / 'score.ly').read_text())


if __name__ == '__main__':
    unittest.main()
