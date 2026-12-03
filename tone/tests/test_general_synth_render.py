import tempfile
import unittest
from pathlib import Path

from minifreak_lab.match_midi import read_midi
from research.general_synth_render import edits, performance, write_midi


class GeneralSynthRenderTest(unittest.TestCase):
    def test_midi_receipt_matches_frozen_render_commands(self) -> None:
        events = performance(3031, "keys")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "keys.mid"
            write_midi(path, events)
            actual = read_midi(path)
        self.assertEqual(len(actual.events), len(events))
        for (message, time), (expected, timestamp) in zip(actual.events, events, strict=True):
            self.assertEqual(message, expected)
            self.assertAlmostEqual(time, timestamp, places=6)

    def test_patch_settings_and_performances_are_partition_specific(self) -> None:
        for engine in ("surge", "dexed"):
            self.assertEqual(edits(engine, "pad", 3031), edits(engine, "pad", 3031))
            self.assertNotEqual(edits(engine, "pad", 3031), edits(engine, "pad", 10031))
        self.assertNotEqual(performance(3031, "pad"), performance(10031, "pad"))
