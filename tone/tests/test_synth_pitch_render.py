import tempfile
import unittest
from pathlib import Path

from minifreak_lab.match_midi import read_midi
from research.synth_pitch_render import midi


class ProbeMidiTest(unittest.TestCase):
    def test_splits_use_different_pitches_and_glide_overlaps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tune = Path(tmp) / "tune.mid"
            test = Path(tmp) / "test.mid"
            glide = Path(tmp) / "glide.mid"
            midi(tune, "tune", False)
            midi(test, "test", False)
            midi(glide, "test", True)
            a, b, c = (read_midi(p) for p in (tune, test, glide))

        def pitches(phrase_events: tuple[tuple[bytes, float], ...]) -> list[int]:
            return [e[1] for e, _ in phrase_events if e[0] == 0x90 and e[2]]

        self.assertEqual(pitches(a.events)[:7], [48, 60, 67, 64, 71, 53, 55])
        self.assertEqual(pitches(b.events)[:7], [57, 69, 74, 62, 65, 77, 50])
        self.assertEqual(len(a.note_spans), 12)
        self.assertEqual(len(b.note_spans), 12)
        self.assertEqual(len(c.note_spans), 7)
        self.assertGreater(c.note_spans[0][1], c.note_spans[1][0])
