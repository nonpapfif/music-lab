"""Checks for the fixed real-QC truth and nominal recovery diagnostics."""

import unittest
from dataclasses import asdict

from guitar_tone_match import Settings
from guitar_tone_match2 import from_v1
from research.real_guitar_tone_gt import score_dials, score_settings, truths


class RealToneGroundTruthTests(unittest.TestCase):
    def test_scene_switch_inventory(self) -> None:
        rows = truths()
        self.assertEqual(len(rows), 28)
        self.assertFalse(rows["7C-F"]["switches"]["drive"])
        self.assertTrue(rows["7C-H"]["switches"]["drive"])
        self.assertEqual(rows["7F-F"]["delay"], (268, 22, 16))
        self.assertEqual(len(rows["7D-G"]["amps"]), 2)

    def test_same_nolly_proxy_scoring(self) -> None:
        settings = Settings(delay_mix=16, delay_ms=260, delay_feedback=20)
        truth = truths()["7F-F"]
        v1 = score_settings(asdict(settings), 1, truth)
        v2 = score_settings(asdict(from_v1(settings)), 2, truth)
        self.assertEqual(v1, v2)
        self.assertEqual(
            v1["delay_nominal_errors"], {"delay_ms": 8, "delay_feedback": 2, "delay_mix": 0}
        )
        self.assertFalse(v1["amp_exact"])

    def test_single_block_dial_scoring_only(self) -> None:
        settings = asdict(Settings(reverb_mix=10, reverb_decay=1.0))
        truth = truths()["7C-H"]
        p = score_settings(settings, 1, truth)
        self.assertAlmostEqual(score_dials("7C-H", settings, p)["reverb_decay_abs_s"], 0.2)
        self.assertEqual(
            score_dials("7B-A", settings, score_settings(settings, 1, truths()["7B-A"])), {}
        )
