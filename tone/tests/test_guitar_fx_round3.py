"""Targeted estimates, split, archive integrity and opt-in candidate behavior."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from pedalboard.io import AudioFile

from guitar_fx import CLASSES, NUMERIC, SR, VERSION, analyze, features
from guitar_fx_detail import (
    detail_features,
    evaluate_detail,
    modulation_features,
    parameter_candidates,
    spectral_features,
)
from research.guitar_fx_mod_rate3 import real_manifests
from research.guitar_fx_real_data import directory, extract_member
from research.guitar_fx_real_evaluate import physical_values, real_row
from research.guitar_fx_round3 import metrics, validate_training_players


class GuitarDetailTest(unittest.TestCase):
    def test_exact_echo_and_feedback(self) -> None:
        rng = np.random.default_rng(19)
        dry = rng.normal(size=2000).astype(np.float32)
        lag = round(.237*SR)
        signal = np.zeros((1, 4*SR), np.float32)
        signal[0, :len(dry)] = .6*dry
        for i in range(1, 10):
            signal[0, i*lag:i*lag+len(dry)] = .4*.35**(i-1)*dry
        extra, m = detail_features(signal)
        self.assertAlmostEqual(m["detail_echo_ms"], 237, delta=1)
        self.assertAlmostEqual(m["detail_echo_feedback"], .35, delta=.06)
        lags, local = parameter_candidates("delay_ms", extra, 350.)
        self.assertEqual(len(lags), len(local))
        self.assertLess(np.min(abs(lags-237)), 1)

    def test_modulation_and_harmonic_measurements(self) -> None:
        t = np.arange(4*SR)/SR
        clean = np.asarray(np.sin(2*np.pi*220*t)[None, :], np.float32)
        mod = np.asarray(clean*(.6+.4*np.cos(2*np.pi*3*t)), np.float32)
        extra, _ = detail_features(mod)
        rates, local = parameter_candidates("mod_rate_hz", extra, 1.)
        self.assertLess(np.min(abs(rates-3)), .1)
        self.assertEqual(len(rates), len(local))
        harmonic = spectral_features(np.asarray(np.tanh(4*clean), np.float32))[1]
        reference = spectral_features(clean)[1]
        self.assertGreater(harmonic["detail_upper_harmonic_ratio"],
                           reference["detail_upper_harmonic_ratio"]+.05)

    def test_stereo_modulation_spectrum(self) -> None:
        t = np.arange(4*SR)/SR
        mid = np.sin(2*np.pi*220*t)+.1*np.sin(2*np.pi*330*t)
        side = mid*(.3+.15*np.sin(2*np.pi*2*t))
        audio = np.asarray([mid+side, mid-side], np.float32)
        stereo, direct = modulation_features(audio)
        mono, _ = modulation_features(audio[:1])
        self.assertEqual(len(stereo), len(mono))
        self.assertTrue(np.isfinite(stereo).all())
        self.assertAlmostEqual(direct[2], 2., delta=.1)

    def test_overridden_gate_and_numeric_clamp(self) -> None:
        model = {
            "version": 1, "mean": [0., 0.], "scale": [1., 1.],
            "heads": {
                "presence_delay": {"method": "constant", "classes": ["none", "on"],
                                   "value": "none"},
                "active_delay": {"method": "constant", "classes": ["on"], "value": "on"},
                "delay_ms": {"method": "direct", "key": "echo", "min": 100., "max": 600.},
            },
        }
        old = {"presence_delay": "on", "delay": "on", "delay_ms": 350., "gain": "clean"}
        new = evaluate_detail([0.], [1.], {"echo": 900.}, old, model)
        self.assertEqual(new["delay"], "none")
        self.assertEqual(new["delay_ms"], 600.)
        self.assertEqual(new["gain"], "clean")
        self.assertEqual(old["delay"], "on")

    def test_opt_in_cli_does_not_alter_legacy_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"wave.wav"
            t = np.arange(4*SR)/SR
            audio = np.asarray(.1*np.sin(2*np.pi*220*t)[None, :], np.float32)
            with AudioFile(str(path), "w", SR, 1) as out:
                out.write(audio)
            vec, _ = features(audio)
            extra, _ = detail_features(audio)
            model: dict[str, Any] = {
                "version": VERSION, "window_seconds": 4,
                "mean": [0.]*len(vec), "scale": [1.]*len(vec), "features": [],
                "heads": {name: {"method": "rules"} for name in CLASSES},
                "numeric": {name: {"method": "rules", "min": -12000., "max": 12000.}
                            for name in NUMERIC},
            }
            before = analyze(path, 0, 4, model)
            length = len(vec)+len(extra)
            model["detail"] = {
                "version": 1, "mean": [0.]*length, "scale": [1.]*length,
                "heads": {
                    "presence_delay": {"method": "constant", "classes": ["on"], "value": "on"},
                    "active_delay": {"method": "constant", "classes": ["on"], "value": "on"},
                    "delay_ms": {"method": "constant", "value": 375., "min": 70., "max": 700.},
                    "amp_gain_fraction": {"method": "constant", "value": .6, "min": 0., "max": 1.},
                },
            }
            after = analyze(path, 0, 4, model, bpm=120)
            self.assertNotIn("detail_echo_ms", before["measurements"])
            self.assertEqual(after["estimates"]["delay_note_candidate"], "dotted eighth")
            self.assertEqual(after["nominal_amp_gain_fraction_candidate"], .6)
            delay = next(b for b in after["quad_cortex"]["additional_effect_candidates"]
                         if b["name"] == "Digital Delay")
            self.assertEqual(delay["starting_values"]["Time (ms)"], 375)
            self.assertEqual(after["quad_cortex"]["status"], "pending_user_listening")
            model["detail"]["heads"]["presence_modulation"] = {
                "method": "constant", "classes": ["on"], "value": "on"}
            model["detail"]["heads"]["active_modulation"] = {
                "method": "constant", "classes": ["tremolo"], "value": "tremolo"}
            model["modulation_detail"] = {"method": "direct", "index": 0}
            rate = analyze(path, 0, 4, model)
            self.assertIn("detail_modulation_phase_rate_candidates_hz", rate["measurements"])
            self.assertAlmostEqual(
                rate["estimates"]["mod_rate_hz"],
                rate["measurements"]["detail_modulation_phase_rate_candidates_hz"][0])
            self.assertEqual(rate["estimates"]["modulation"], "tremolo")

    def test_sparse_supported_tail_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = np.zeros((1, 24110), np.float32)
            audio[0, -180:] = .1*np.sin(2*np.pi*196*np.arange(180)/SR)
            path = root/"tail.wav"
            with AudioFile(str(path), "w", SR, 1) as out:
                out.write(audio)
            vector, _ = features(audio)
            reference = np.ones((1, 4*SR), np.float32)*.1
            extra, _ = detail_features(reference)
            length = len(vector)+len(extra)
            model = {
                "version": VERSION, "window_seconds": 4,
                "mean": [0.]*len(vector), "scale": [1.]*len(vector), "features": [],
                "heads": {name: {"method": "rules"} for name in CLASSES},
                "numeric": {name: {"method": "rules", "min": -12000., "max": 12000.}
                            for name in NUMERIC},
                "detail": {"version": 1, "mean": [0.]*length, "scale": [1.]*length,
                           "heads": {}},
                "modulation_detail": {"method": "direct", "index": 0},
            }
            model_path = root/"model.json"
            model_path.write_text(json.dumps(model))
            result = subprocess.run(
                [sys.executable, "-m", "guitar_fx", str(path), "--model", str(model_path)],
                cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            record = json.loads(result.stdout)
            self.assertAlmostEqual(record["duration_s"], 24110/SR)
            self.assertEqual(record["quad_cortex"]["status"], "pending_user_listening")
            self.assertIn("window_warning", record)
            self.assertIn("detail_modulation_phase_rate_candidates_hz", record["measurements"])
            self.assertTrue(np.isfinite(detail_features(audio)[0]).all())
            self.assertTrue(np.isfinite(modulation_features(audio)[0]).all())

    def test_documented_rate_manifest_layout(self) -> None:
        root = Path("/experiment")
        expected = real_manifests(root)
        readme = (Path(__file__).resolve().parents[1]/"README.md").read_text()
        for manifest in expected.values():
            relative = manifest.relative_to(root)
            self.assertIn(f'"$experiment/{relative}"', readme)
            self.assertIn(f'"$experiment/{relative.parent}"', readme)
        alternate = real_manifests(root, root/"egfx/manifest.json", root/"idmt/manifest.json")
        self.assertEqual(alternate["egfx"], root/"egfx/manifest.json")
        self.assertEqual(alternate["idmt"], root/"idmt/manifest.json")

    def test_crc_and_metadata(self) -> None:
        buff = io.BytesIO()
        with zipfile.ZipFile(buff, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("Chorus/Bridge/1-0.wav", b"example")
        payload = buff.getvalue()
        members = directory(payload)
        self.assertEqual(extract_member(payload, 0, members[0]), b"example")
        with self.assertRaises(ValueError):
            extract_member(payload, 0, dict(members[0], crc=0))
        with self.assertRaises(ValueError):
            extract_member(payload, 0, dict(members[0], name="wrong.wav"))
        self.assertEqual(physical_values({"Delay": "0.23 s", "Mix": "40%"}, "delay"),
                         {"delay_ms": 230., "delay_mix": .4})
        self.assertEqual(physical_values(
            {"Time": "397 ms", "Feedback Level": "39%%", "Mix": "0.7:1.3"}, "delay"),
            {"delay_ms": 397., "delay_feedback": .39, "delay_mix": .65})
        item = {"archive": "Digital-Delay", "name": "test.wav", "path": "/example",
                "instrument": "strat"}
        row = real_row(item, "egfx")
        self.assertEqual(row["truth"]["delay_ms"], 500.)
        self.assertNotIn("delay_feedback", row["truth"])

    def test_reject_leak_and_count_missing_estimates(self) -> None:
        with self.assertRaises(ValueError):
            validate_training_players([{"source": "04_song", "split": "test"}])
        with self.assertRaises(ValueError):
            validate_training_players([{"source": "01_a", "split": "train"},
                                       {"source": "01_b", "split": "tune"}])
        result = metrics([
            {"truth": {"delay_ms": 300.}, "v2": {"delay_ms": 300.}, "tempo_bpm": None},
            {"truth": {"delay_ms": 300.}, "v2": {}, "tempo_bpm": None},
        ], "v2")
        self.assertEqual(result["delay_ms"]["tolerance_rate"], .5)


if __name__ == "__main__":
    unittest.main()
