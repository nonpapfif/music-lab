"""Section bounds, reference ranking, and documented test labels."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from pedalboard.io import AudioFile

from guitar_tone_features import RATE
from research.song_tone_bank_diagnostics import expected_cabs, score
from research.song_tone_settings import bank_amp, rank, window


class SongToneSettingsTests(unittest.TestCase):
    def test_window_stays_inside_section_and_uses_loudest_complete_excerpt(self) -> None:
        audio = np.zeros((1, 6 * RATE), np.float32)
        audio[:, 2*RATE:4*RATE] = .1
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.wav"
            with AudioFile(str(path), "w", RATE, 1) as output:
                output.write(audio)
            selected = window(path, 1., 5., 2.)
            self.assertEqual(selected["start_s"], 2.)
            self.assertEqual(selected["duration_s"], 2.)
            self.assertEqual(selected["status"], "candidate")
            self.assertEqual(window(path, 0., .75, 2.)["status"], "unconfirmed")
            self.assertEqual(window(path, 0., 1., 2.)["status"], "unconfirmed")

    def test_rank_keeps_amp_only_nearest_but_selects_a_complete_chain(self) -> None:
        rng = np.random.default_rng(3)
        target = rng.normal(0, .03, (1, RATE)).astype(np.float32)
        other = np.cumsum(target, axis=1)
        rows = [
            ({"render_id": "licensed-amp", "blocks": [{"name": "amp"}]}, target),
            ({"render_id": "stock-pair", "blocks": [{"name": "amp"}, {"name": "cab"}]},
             other),
        ]
        cache: dict[float, list[object]] = {}
        result = rank(target, rows, cache)
        self.assertEqual(result["nearest"]["render_id"], "licensed-amp")
        self.assertEqual(result["nearest"]["distance"], 0.)
        self.assertEqual(result["alternative"]["render_id"], "stock-pair")
        self.assertEqual(result["best_stock_amp_cab"]["render_id"], "stock-pair")

    def test_reference_slot_excluded_and_dual_amp_not_single(self) -> None:
        self.assertEqual(bank_amp("7A-A"), set())
        self.assertEqual(bank_amp("7D-G"), {"Headroom Hero", "UK C15 TopBoost"})
        self.assertEqual(bank_amp("7C-G"), {"CA Duo Ch3 Vintage"})

    def test_switch_accuracy_uses_both_positive_and_negative_cases(self) -> None:
        effects = ("comp", "drive", "mod", "delay", "reverb")
        yes = dict.fromkeys(effects, True)
        no = dict.fromkeys(effects, False)
        rows = [{"truth": yes, "prediction": yes}, {"truth": no, "prediction": yes}]
        metrics = score(rows, "prediction")
        self.assertEqual(metrics["macro_balanced_accuracy"], .5)
        self.assertEqual(metrics["mean_item_accuracy"], .5)
        self.assertEqual(expected_cabs("7D-G"), {"Headroom Hero Cab", "110 US PRN Gold G10"})


if __name__ == "__main__":
    unittest.main()
