"""Synthetic checks for the parity measurements and fixed post-EQ."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from quad_cortex.reamp_dataset import DIGITAL_ROUTE, ReampDataset, sha256
from research.au_qc_parity import (
    CENTERS,
    INPUTS,
    NAMES,
    TEST,
    TRAIN,
    apply_eq,
    estimate_lag,
    fit_eq,
    pair_metrics,
    qc_rows,
    screen,
)
from research.qc_reamp_run_pcom import FAMILIES


class AuQcParityTest(unittest.TestCase):
    def test_positive_rms_match_and_signed_lag(self) -> None:
        x = np.random.default_rng(100).normal(size=48000) * .01
        for delay in (-17, 32):
            q = np.pad(x * .5, (max(delay, 0), max(-delay, 0)))
            a = np.pad(x, (max(-delay, 0), max(delay, 0)))
            self.assertEqual(estimate_lag(q, a, 0), delay)
            result = pair_metrics(q, a, 0, probe=False)
            self.assertAlmostEqual(result["gain_difference_db"], -6.0206, places=4)
            self.assertAlmostEqual(result["spectral_band_mae_db"], 0, places=8)
            self.assertGreater(result["null_depth_db"], 200)

    def test_gain_fit_transfers_to_new_waveform(self) -> None:
        rng = np.random.default_rng(7)
        train = rng.normal(size=48000) * .01
        test = rng.normal(size=48000) * .01
        gains = fit_eq([(train * 2, train)])
        np.testing.assert_allclose(gains, 20 * np.log10(2), atol=1e-10)
        np.testing.assert_allclose(apply_eq(test, gains), test * 2, atol=1e-12)
        self.assertTrue(set(TRAIN).isdisjoint(TEST))

    def test_frequency_correction_transfers_to_new_waveform(self) -> None:
        rng = np.random.default_rng(23)
        x = rng.normal(size=48000) * .01
        y = rng.normal(size=48000) * .01
        planted = np.linspace(-6, 6, 24).tolist()
        target = apply_eq(y, planted)
        fitted = fit_eq([(apply_eq(x, planted), x)])
        before = pair_metrics(target, y, 0, probe=False)["spectral_band_mae_db"]
        corrected = pair_metrics(target, apply_eq(y, fitted), 0, probe=False)
        self.assertGreater(before, 2)
        self.assertLess(corrected["spectral_band_mae_db"], .3)

    def test_equal_rms_does_not_hide_waveform_error(self) -> None:
        rng = np.random.default_rng(10)
        x = rng.normal(size=48000) * .01
        y = np.roll(x, 200)
        result = pair_metrics(x, y, 0, probe=False)
        self.assertLess(result["null_depth_db"], 0)
        self.assertLess(result["spectral_band_mae_db"], .1)

    def test_probe_detects_known_harmonic_error(self) -> None:
        q = np.zeros(256576)
        a = q.copy()
        for i in range(4):
            start = round((.25 + 1.25 * i) * 48000)
            phase = 2 * np.pi * 110 * np.arange(48000) / 48000
            q[start:start+48000] = .01 * (np.sin(phase) + .1 * np.sin(2*phase))
            a[start:start+48000] = .01 * (np.sin(phase) + .01 * np.sin(2*phase))
        result = pair_metrics(q, a, 0, probe=True)
        self.assertEqual(len(result["harmonics"]), 4)
        for window in result["harmonics"]:
            self.assertAlmostEqual(window["delta"]["h2_dbc"], 20, places=3)
            self.assertAlmostEqual(window["strong_harmonic_mae_db"], 20, places=3)

    def test_screen_rejects_incomplete_and_larger_than_step(self) -> None:
        metrics = dict(
            null_depth_db=25, lag_at_search_edge=False,
            spectral_band_mae_db=.2, dynamics_envelope_mae_db=.5,
            harmonics=[dict(input_peak_dbfs=level, strong_harmonic_mae_db=.1,
                            qc={"thd_db": -30}, candidate={"thd_db": -30},
                            delta={"thd_db": 0}, null_depth_db=25)
                       for level in (-50, -40, -30, -20)],
        )
        rows: list[dict[str, Any]] = [
            dict(point=point, input=key, split="test", nominal=metrics.copy(),
                 qc_neighbours={"mid": {"spectral_band_mae_db": .3}})
            for point in TEST for key in INPUTS
        ]
        self.assertTrue(screen(rows, "nominal")["waveform_pass"])
        rows[0]["nominal"]["spectral_band_mae_db"] = .3
        self.assertFalse(screen(rows, "nominal")["coarse_pass"])
        with self.assertRaises(ValueError):
            screen(rows[:-1], "nominal")

    def test_rejects_replayed_ch2_mid_as_ch1(self) -> None:
        # Identity from qc-reamp/review/repro-pcom.json: all three crops had
        # Ch2 editor receipts but were registered as Ch1 (AU Channel I).
        params = dict(bass="5.0000000", gain="5.0000000", mid="5.0000000",
                      output="-0.0000014", presence="5.0000000", treble="5.0000000")
        block = dict(name="Crunch Amp Ch1", parameters=params)
        asset = dict(path="placeholder.wav", sha256="0" * 64,
                     sample_rate=48000, channels=1, frames=1,
                     logic_source_sha256="a" * 64, logic_start_frame=0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for before, after in ((2, 2), (1, 2), (2, 1), (1, 1)):
                with self.subTest(before=before, after=after):
                    receipt = dict(
                        slot="8A", blocks=[block], firmware="4.1.0",
                        cortex_control_version="4.1.0", master=50, route=DIGITAL_ROUTE,
                        raw_stereo="raw.wav", raw_stereo_sha256="0" * 64,
                        crop_start_frame=0, channel_reduction="identical_left",
                        source_input_sha256="0" * 64, source_sha256="a" * 64,
                        duration_frames=1,
                        latency_frames=68, catalog_plugin="Archetype: Tim Henson X",
                        before=[dict(name=f"Tim Henson Crunch Ch{before}", parameters=params)],
                        after=[dict(name=f"Tim Henson Crunch Ch{after}", parameters=params)],
                    )
                    path = root / "receipt.json"
                    path.write_text(json.dumps(receipt))
                    capture = dict(receipt, readback_verified=True,
                                   readback_receipt=path.name,
                                   readback_receipt_sha256=sha256(path))
                    manifest = root / "manifest.json"
                    manifest.write_text(json.dumps(dict(
                        schema_version=1, measurement_route=DIGITAL_ROUTE,
                        inputs={key: asset for key in INPUTS},
                        renders=[dict(id=f"tim-cherubs-i-mid-{key}", input_id=key,
                                      kind="verified_reamp", slot="8A", audio=asset,
                                      blocks=[block], capture=capture) for key in INPUTS],
                    )))
                    dataset = ReampDataset(manifest)
                    if before == after == 1:
                        self.assertEqual(qc_rows(dataset, "tim-cherubs-i", "mid"), params)
                        wrong = ("Tim Henson", "Cherubs", "cherubs_amp_", "Channel II")
                        with patch.dict(FAMILIES, {"tim-cherubs-i": wrong}):
                            with self.assertRaisesRegex(ValueError, "AU channel identity"):
                                qc_rows(dataset, "tim-cherubs-i", "mid")
                    else:
                        with self.assertRaisesRegex(ValueError, "editor identity"):
                            qc_rows(dataset, "tim-cherubs-i", "mid")

    def test_committed_correction_table(self) -> None:
        path = Path(__file__).resolve().parents[1] / "research/au_qc_parity_corrections.json"
        table = json.loads(path.read_text())
        self.assertEqual(table["schema_version"], 1)
        self.assertEqual(set(table["amps"]), set(NAMES))
        self.assertEqual(len(table["qc_manifest_sha256"]), 64)
        self.assertEqual(len(table["composite_sha256"]), 64)
        for family, fit in table["amps"].items():
            self.assertEqual(fit["amp"], NAMES[family])
            self.assertEqual(tuple(fit["train_points"]), TRAIN)
            self.assertEqual(tuple(fit["test_points"]), TEST)
            self.assertEqual(len(fit["eq_gain_db"]), 24)
            self.assertTrue(np.isfinite(fit["eq_gain_db"]).all())
            np.testing.assert_allclose(fit["eq_centers_hz"], CENTERS)
            self.assertEqual(len(fit["plugin_executable_sha256"]), 64)
            receipts = fit["training_guitar_receipts"]
            self.assertEqual(len(receipts), 6)
            self.assertEqual({(r["point"], r["input"]) for r in receipts},
                             {(p, key) for p in TRAIN for key in INPUTS[:2]})
            self.assertTrue(all(len(r["qc_sha256"]) == 64 for r in receipts))
            self.assertIn(fit["blend"], (0, 50, 100) if family == "tim-roses" else (None,))
