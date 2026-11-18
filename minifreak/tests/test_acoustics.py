import unittest

import numpy as np

from minifreak_lab.acoustics import measure
from minifreak_lab.experiments import PROTOCOL, read_json


class AcousticTests(unittest.TestCase):
    def setUp(self) -> None:
        self.protocol = read_json(PROTOCOL)
        self.protocol["sample_rate"] = 1000
        self.t = np.arange(12000) / 1000

    def test_antiphase_and_amplitude_do_not_cancel_centroid(self) -> None:
        tone = np.sin(2 * np.pi * 137 * self.t) * ((self.t >= 0.5) & (self.t < 2.5))
        result = measure(np.stack([2 * tone, -2 * tone]), self.protocol)
        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["raw_over_one"])
        self.assertFalse(result["preview_clips"])
        self.assertAlmostEqual(result["metrics"]["centroid_hz"]["value"], 137, delta=0.02)
        self.assertEqual(measure(5 * tone, self.protocol)["status"], "preview_clip")

    def test_short_nonstationary_note_uses_median_of_active_frames(self) -> None:
        low = 0.05 * np.sin(2 * np.pi * 100 * self.t) * ((self.t >= 0.5) & (self.t < 0.82))
        high = np.sin(2 * np.pi * 300 * self.t) * ((self.t >= 0.82) & (self.t < 0.9))
        tone = low + high
        centroid = measure(tone, self.protocol)["metrics"]["centroid_hz"]
        self.assertAlmostEqual(centroid["value"], 100, delta=0.5)
        self.assertGreater(centroid["valid_frames"], 0)
        self.assertLess(centroid["valid_frames"], centroid["analyzed_frames"])
        power = np.square(np.abs(np.fft.rfft(tone[500:2500])))
        bins = np.fft.rfftfreq(2000, d=0.001)
        self.assertGreater(float(np.dot(bins, power) / power.sum()), 280)

    def test_signal_outside_note_on_has_no_valid_centroid_frames(self) -> None:
        tone = np.sin(2 * np.pi * 100 * self.t) * (self.t >= 2.5)
        centroid = measure(tone, self.protocol)["metrics"]["centroid_hz"]
        self.assertEqual(centroid["status"], "undefined_insufficient_signal")
        self.assertIsNone(centroid["value"])
        self.assertEqual(centroid["valid_frames"], 0)

    def test_attack_and_release_times_against_linear_rise_exponential_decay(self) -> None:
        on = np.clip((self.t - 0.7) / 0.5, 0, 1)
        envelope = on * np.exp(-np.maximum(self.t - 2.5, 0) / 0.2)
        metrics = measure(envelope, self.protocol)["metrics"]
        self.assertAlmostEqual(metrics["onset_delay_seconds"]["value"], 0.25, delta=0.01)
        self.assertAlmostEqual(metrics["attack_10_90_seconds"]["value"], 0.4, delta=0.01)
        self.assertAlmostEqual(
            metrics["release_to_minus_20db_seconds"]["value"], 0.2 * np.log(10), delta=0.01
        )
        self.assertGreater(metrics["late_tail_relative_energy"]["value"], 0)

    def test_early_decay_censored_release_and_failure_states(self) -> None:
        early = ((self.t >= 0.5) & (self.t < 0.6)).astype(float)
        held = (self.t >= 0.5).astype(float)
        self.assertEqual(
            measure(early, self.protocol)["metrics"]["release_to_minus_20db_seconds"]["status"],
            "undefined_insufficient_signal",
        )
        self.assertEqual(
            measure(held, self.protocol)["metrics"]["release_to_minus_20db_seconds"]["status"],
            "right_censored",
        )
        self.assertEqual(measure(held * 0, self.protocol)["status"], "silence")
        held[0] = np.nan
        self.assertEqual(measure(held, self.protocol)["status"], "nonfinite")
