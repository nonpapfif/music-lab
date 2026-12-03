"""Round-2 presence gating, honest partial labels and shared lock behavior."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
from pedalboard.io import AudioFile

from guitar_fx import CLASSES, NUMERIC, SR, VERSION, features, predict
from research.guitar_fx_round2_data import truth_for
from research.guitar_fx_round2_fit import score, validate_players
from research.run_guitar_fx_separation import run_one


class Round2Test(unittest.TestCase):
    def test_presence_gate_and_rbf_prediction(self) -> None:
        model: dict[str, Any] = {
            "version": VERSION, "mean": [0.], "scale": [1.], "features": [],
            "rbf": {"matrix": [[1.]], "phase": [0.]},
            "heads": {"presence_drive": {"method": "rbf_ridge", "classes": ["none", "on"],
                                        "weights": [[0., 0.], [-1., 1.]]}},
            "active_heads": {"drive": {"method": "constant", "value": "overdrive"}},
            "numeric": {},
        }
        self.assertEqual(predict([0.], model)[0]["drive"], "overdrive")
        self.assertEqual(predict([3.14], model)[0]["drive"], "none")
        self.assertEqual(predict([3.14], model)[0]["presence_drive"], "none")

    def test_model_window_default_is_opt_in(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wave = np.asarray(.1*np.sin(2*np.pi*220*np.arange(6*SR)/SR), np.float32)[None, :]
            path = root/"input.wav"
            with AudioFile(str(path), "w", SR, 1) as output:
                output.write(wave)
            vector, _ = features(wave[:, :4*SR])
            model = {
                "version": VERSION, "window_seconds": 4,
                "mean": [0.] * len(vector), "scale": [1.] * len(vector), "features": [],
                "heads": {name: {"method": "rules"} for name in CLASSES},
                "numeric": {name: {"method": "rules", "min": -12000., "max": 12000.}
                            for name in NUMERIC},
            }
            model_path = root/"model.json"
            model_path.write_text(json.dumps(model))
            result = subprocess.run(
                [sys.executable, "-m", "guitar_fx", str(path), "--model", str(model_path)],
                check=True, cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
            )
            record = json.loads(result.stdout)
            self.assertEqual(record["duration_s"], 4.)
            self.assertEqual(record["model_window_seconds"], 4.)
            self.assertNotIn("window_warning", record)

    def test_round1_artifact_still_predicts(self) -> None:
        model = {
            "version": 1, "mean": [0.], "scale": [1.], "features": [[0.]],
            "heads": {"gain": {"method": "ridge", "classes": ["clean", "high"],
                               "weights": [[1., 0.], [-1., 1.]]}},
            "numeric": {},
        }
        self.assertEqual(predict([1.], model)[0]["gain"], "high")

    def test_au_unknown_reverb_subtype_and_gain_are_not_fabricated(self) -> None:
        truth = truth_for("Nolly", {
            "overdrive_1_active": True, "compressor_active": False,
            "delay_2_active": False, "reverb_active": True,
            "reverb_decay": "1.4s", "amp_type": "Clean", "clean_amp_gain": 70.,
        })
        self.assertEqual(truth["presence_reverb"], "on")
        self.assertNotIn("reverb", truth)
        self.assertNotIn("gain", truth)
        self.assertEqual(truth["amp_gain_fraction"], .7)
        self.assertEqual(truth["drive"], "overdrive")

    def test_player_split_checks_unseen_performance(self) -> None:
        rows = [{"source": "00_A", "split": "train"}, {"source": "00_B", "split": "tune"},
                {"source": "04_C", "split": "test"}]
        with self.assertRaisesRegex(ValueError, "Player"):
            validate_players(rows)

    def test_failed_separation_counts_as_miss(self) -> None:
        items: list[dict[str, Any]] = [
            {"source": "04", "truth": {"delay": "none", "presence_delay": "none"},
             "trained": {"delay": "none", "presence_delay": "none"}, "error": None},
            {"source": "05", "truth": {"delay": "on", "presence_delay": "on"},
             "trained": {}, "error": "silent"},
        ]
        result = score(items, "trained")
        self.assertEqual(result["presence_macro_mean"], .5)
        self.assertEqual(result["failed"], 1)
        self.assertEqual(result["presence_source_accuracy"]["per_source"]["05"], 0.)

    def test_shared_lock_is_never_taken_from_another_worker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shared = Path(tmp)
            root = shared/"guitar-fx"
            batch = root/"round2"/"sep"/"train-00"
            batch.mkdir(parents=True)
            (batch/"manifest.json").write_text(json.dumps([]))
            lock = shared/"sep.lock"
            lock.mkdir()
            owner = lock/"owner"
            owner.write_text("other worker")
            with patch("research.run_guitar_fx_separation.subprocess.Popen") as process:
                self.assertEqual(run_one(root), 75)
                process.assert_not_called()
            self.assertEqual(owner.read_text(), "other worker")

    def test_queue_yields_after_one_batch_and_requeues(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shared = Path(tmp)
            root = shared/"guitar-fx"
            for name in ("train-00", "train-01"):
                batch = root/"round2"/"sep"/name
                batch.mkdir(parents=True)
                (batch/"manifest.json").write_text("[]")
            (shared/"sep.queue").write_text("acc-guitar-fx guitar-dispatch\nother worker\n")
            (shared/"sep.reserved").write_text("acc-guitar-fx guitar-dispatch")
            proc = MagicMock(returncode=0)
            with (patch.dict(os.environ, {"MCOPY_ASSETS_ROOT": tmp}),
                  patch("research.run_guitar_fx_separation.subprocess.Popen",
                        return_value=proc) as process):
                self.assertEqual(run_one(root), 75)
                process.assert_called_once()
                proc.wait.assert_called_once()
            self.assertFalse((shared/"sep.lock").exists())
            self.assertEqual((shared/"sep.queue").read_text(),
                             "other worker\nacc-guitar-fx guitar-dispatch\n")
            self.assertEqual((shared/"sep.reserved").read_text().strip(), "other worker")

    def test_supervisor_window_can_run_more_than_one_batch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shared = Path(tmp)
            root = shared/"guitar-fx"
            for name in ("train-00", "train-01"):
                batch = root/"round2"/"sep"/name
                batch.mkdir(parents=True)
                (batch/"manifest.json").write_text("[]")
            (shared/"sep.queue").write_text("acc-guitar-fx guitar-dispatch\nother worker\n")
            (shared/"sep.reserved").write_text("acc-guitar-fx guitar-dispatch")
            proc = MagicMock(returncode=0)
            with (patch.dict(os.environ, {"MCOPY_ASSETS_ROOT": tmp}),
                  patch("research.run_guitar_fx_separation.subprocess.Popen",
                        return_value=proc) as process):
                self.assertEqual(run_one(root, exclusive_window=True), 0)
                self.assertEqual(process.call_count, 2)
            self.assertFalse((shared/"sep.lock").exists())
            self.assertEqual((shared/"sep.queue").read_text(), "other worker\n")
            self.assertEqual((shared/"sep.reserved").read_text().strip(), "other worker")

    def test_reservation_prevents_start(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shared = Path(tmp)
            (shared/"sep.reserved").write_text("acc-separation")
            with patch("research.run_guitar_fx_separation.subprocess.Popen") as process:
                self.assertEqual(run_one(shared/"guitar-fx"), 75)
                process.assert_not_called()
            self.assertFalse((shared/"sep.lock").exists())


if __name__ == "__main__":
    unittest.main()
