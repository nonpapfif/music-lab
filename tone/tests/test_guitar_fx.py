"""Signal-only measurements and offline candidate mapping tests."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from pedalboard.io import AudioFile

from guitar_fx import CLASSES, NUMERIC, SR, VERSION, candidate, delay_note, features, predict, rules
from quad_cortex.qc_catalog import load_catalog
from research.guitar_fx_evaluate import validate_split


class GuitarEffectsTest(unittest.TestCase):
    def test_stereo_fraction_and_level_invariance(self) -> None:
        t = np.arange(2*SR) / SR
        x = np.asarray(.2*np.sin(2*np.pi*220*t), dtype=np.float32)
        mono = x[None, :]
        stereo = np.stack([x, -x])
        a, m = features(mono)
        b, _ = features(mono*.5)
        np.testing.assert_allclose(a, b, atol=1e-4)
        self.assertEqual(m["side_energy_fraction"], 0)
        self.assertAlmostEqual(features(stereo)[1]["side_energy_fraction"], 1, places=6)
        self.assertAlmostEqual(m["centroid_hz"], 220, delta=30)

    def test_echo_recurrence(self) -> None:
        rng = np.random.default_rng(67)
        x = np.zeros(3*SR, np.float32)
        burst = rng.normal(size=2000).astype(np.float32)*.1
        lag = int(.33*SR)
        for i in range(3):
            x[10000+i*lag:12000+i*lag] = .6**i * burst
        _, m = features(x[None, :])
        self.assertAlmostEqual(m["echo_lag_ms"], 330, delta=1)
        self.assertGreater(m["echo_correlation"], .4)

    def test_reject_silent_and_short_audio(self) -> None:
        for x in (np.zeros((1, 2*SR), np.float32), np.ones((1, 20), np.float32),
                  np.full((1, SR), np.nan, np.float32)):
            with self.assertRaises(ValueError):
                features(x)

    def test_delay_note_at_known_tempo(self) -> None:
        self.assertEqual(delay_note(375, 120), "dotted eighth")
        self.assertEqual(delay_note(250, 120), "eighth")
        self.assertIsNone(delay_note(620, 120))

    def test_recording_split_disjoint(self) -> None:
        rows = [{"source": "a", "split": "train"}, {"source": "b", "split": "tune"},
                {"source": "c", "split": "test"}]
        validate_split(rows)
        rows[-1]["source"] = "a"
        with self.assertRaises(ValueError):
            validate_split(rows)

    def test_model_heads(self) -> None:
        model: dict[str, Any] = {
            "version": VERSION, "mean": [0., 0.], "scale": [1., 1.],
            "features": [[-1., 0.], [1., 0.]],
            "heads": {
                "gain": {"method": "knn", "classes": ["clean", "high"],
                         "labels": [0, 1], "k": 1},
                "delay": {"method": "ridge", "classes": ["none", "on"],
                          "weights": [[0., 0.], [-1., 1.], [0., 0.]]},
            },
            "numeric": {
                "delay_ms": {"method": "knn", "indices": [0, 1], "values": [150., 400.],
                             "k": 1, "min": 150., "max": 400.},
                "comp_ratio": {"method": "ridge", "weights": [4., 0., 0.],
                               "min": 2., "max": 8.},
            },
        }
        p, s = predict([1., 0.], model)
        self.assertEqual(p, {"gain": "high", "delay": "on", "delay_ms": 400., "comp_ratio": 4.})
        self.assertEqual(s["gain"], 1.)
        self.assertGreater(s["delay"], 0.)
        with self.assertRaises(ValueError):
            predict([1.], model)

    def test_candidates_reference_only_native_catalog(self) -> None:
        x = np.random.default_rng(1).normal(size=(1, 2*SR)).astype(np.float32)*.1
        _, m = features(x)
        p = dict(rules(m), gain="crunch", drive="distortion", compression="on",
                 modulation="rotary", reverb="hall", delay="on", wah="on", pitch="up",
                 pitch_semitones=12)
        chain = candidate(p, m)
        self.assertEqual(chain["status"], "pending_user_listening")
        native = {row["name"] for row in load_catalog()
                  if row["kind"] == "device" and not row["required_plugin"]}
        extras = chain["additional_effect_candidates"]
        self.assertEqual({b["name"] for b in extras}, {
            "Rodent Drive", "VCA Comp", "Rotary", "Hall", "Digital Delay",
            "Auto Wah", "Poly Octaver", "Low-High Cut",
        })
        self.assertTrue(all(b["name"] in native for b in chain["blocks"] + extras))
        self.assertEqual(next(b for b in extras if b["name"] == "Rotary")["placement"], "after_cab")

    def test_cli_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"guitar.wav"
            t = np.arange(2*SR) / SR
            x = np.asarray(.1*np.sin(2*np.pi*220*t), dtype=np.float32)[None, :]
            with AudioFile(str(path), "w", SR, 1) as f:
                f.write(x)
            proc = subprocess.run(
                [sys.executable, "-m", "guitar_fx", str(path), "--duration", "2", "--bpm", "100"],
                check=True, capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1],
            )
            data = json.loads(proc.stdout)
            self.assertEqual(data["source"], str(path))
            self.assertEqual(data["quad_cortex"]["status"], "pending_user_listening")
            self.assertIsNone(data["model"])
            vector, _ = features(x)
            model_path = Path(tmp)/"model.json"
            model = {
                "version": VERSION, "mean": [0.] * len(vector),
                "scale": [1.] * len(vector), "features": [[0.] * len(vector)],
                "heads": {name: {"method": "rules"} for name in CLASSES},
                "numeric": {name: {"method": "rules", "min": -12000., "max": 12000.}
                            for name in NUMERIC},
            }
            model_path.write_text(json.dumps(model))
            proc = subprocess.run(
                [sys.executable, "-m", "guitar_fx", str(path), "--duration", "2",
                 "--model", str(model_path)],
                check=True, capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1],
            )
            trained = json.loads(proc.stdout)
            self.assertEqual(trained["model"], str(model_path))
            self.assertEqual(trained["quad_cortex"]["status"], "pending_user_listening")


if __name__ == "__main__":
    unittest.main()
