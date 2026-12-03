"""Synthetic tests of measurement math, not hardware validation."""

from __future__ import annotations

import unittest

import numpy as np

from research.qc_reamp_metrics import compare, harmonics, loopback


class QcReampMetricsTest(unittest.TestCase):
    def test_loopback_recovers_signed_latency_and_gain(self) -> None:
        x = np.random.default_rng(44).normal(size=48000) * .01
        y = np.pad(x * .5, (321, 0))
        result = loopback(x, y)
        self.assertEqual(result["latency_frames"], 321)
        self.assertAlmostEqual(result["gain_db"], -6.0206, places=3)
        self.assertAlmostEqual(result["correlation"], 1, places=6)

    def test_level_matched_metrics(self) -> None:
        x = np.random.default_rng(1).normal(size=48000) * .01
        y = np.pad(x * .25, (100, 0))
        result = compare(y, x, 100)
        self.assertAlmostEqual(result["gain_difference_db"], -12.0412, places=3)
        self.assertAlmostEqual(result["spectral_band_mae_db"], 0, places=6)
        self.assertAlmostEqual(result["dynamics_envelope_mae_db"], 0, places=6)
        self.assertGreater(compare(x + .03*np.sin(np.arange(len(x))*.01), x)
                           ["spectral_band_mae_db"], 0)

    def test_known_harmonic_ratios(self) -> None:
        phase = 2*np.pi*110*np.arange(48000)/48000
        data = .01*(np.sin(phase) + .1*np.sin(2*phase) + .01*np.sin(3*phase))
        result = harmonics(data)
        self.assertAlmostEqual(result["h2_dbc"], -20, places=3)
        self.assertAlmostEqual(result["h3_dbc"], -40, places=3)
        self.assertAlmostEqual(result["thd_db"], -19.9568, places=3)
        with self.assertRaises(ValueError):
            harmonics(np.zeros(48000))
