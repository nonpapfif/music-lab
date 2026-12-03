"""Instrument grouping, paired uncertainty and non-destructive family adaptation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from pedalboard.io import AudioFile

from guitar_fx import CLASSES, NUMERIC, SR, VERSION, analyze, features
from guitar_fx_detail import detail_features
from guitar_fx_real import FAMILIES, adapted_families, family_vector
from research.guitar_fx_real_round4_data import dry_key, freeze, instrument
from research.guitar_fx_round4 import paired_interval


class RealFamilyTest(unittest.TestCase):
    def test_recording_group_ignores_effect_and_pickup_for_instrument_split(self) -> None:
        a = "Gitarre monophon/Samples/Chorus/G61-45105-3311-28086.wav"
        b = "Gitarre monophon2/Samples/Reverb/G61-45105-2231-41111.wav"
        self.assertEqual(dry_key(a, "idmt"), dry_key(b, "idmt"))
        self.assertEqual(instrument(a, "idmt"), "idmt-schecter")
        self.assertEqual(instrument(a.replace("G61", "G71"), "idmt"), "idmt-schecter")
        self.assertEqual(instrument(a.replace("G61", "G81"), "idmt"), "idmt-chester")
        self.assertEqual(instrument(a.replace("G61", "G91"), "idmt"), "idmt-chester")
        self.assertEqual(dry_key("Chorus/Neck/1-0.wav", "egfx"), "Neck/1-0.wav")
        self.assertEqual(instrument("Chorus/Neck/1-0.wav", "egfx"),
                         instrument("Clean/Bridge/1-0.wav", "egfx"))
        with self.assertRaises(ValueError):
            instrument("Bass monophon/Samples/Chorus/B51-45105-3311-00123.wav", "idmt")

    def test_frozen_confirmation_rejects_different_exclusion_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            split = root/"split.json"
            split.write_text('{"excluded_split_sha256": "different"}')
            previous = root/"previous.json"
            previous.write_text("{}")
            with self.assertRaisesRegex(ValueError, "different exclusion receipt"):
                freeze(root, root, previous)
            self.assertEqual(split.read_text(), '{"excluded_split_sha256": "different"}')

    def test_cluster_bootstrap_is_paired_by_dry_note(self) -> None:
        rows = [{"source": key, "old_correct": False, "new_correct": True}
                for key in ("a", "b", "c") for _ in range(4)]
        result = paired_interval(rows)
        self.assertEqual(result["groups"], 3)
        self.assertEqual(result["n"], 12)
        self.assertEqual(result["interval_95"], [1., 1.])
        unchanged = [dict(r, new_correct=False) for r in rows]
        self.assertEqual(paired_interval(unchanged)["interval_95"], [0., 0.])

    def test_gate_preserves_every_old_prediction_when_not_routed(self) -> None:
        model: dict[str, Any] = {
            "version": 1, "input": "raw", "representation": "ridge",
            "mean": [0., 0., 0.], "scale": [1., 1., 1.],
            "gate_weights": [0., 1., 0., 0.], "threshold": .5,
            "class_mode": "single", "single_classes": ["none", *FAMILIES],
            "single_weights": [[0., 0., 1., 0., 0.]]+[[0.]*5]*3,
            "subtypes": {"modulation": {"classes": ["chorus"],
                                        "weights": [[1.], [0.], [0.], [0.]]}},
        }
        old: dict[str, Any] = {f: "none" for f in FAMILIES}
        old.update({f"presence_{f}": "none" for f in FAMILIES})
        old.update(delay_ms=375., mod_rate_hz=2., gain="clean")
        same, _, routed = adapted_families([0., 0.], [0.], old, model)
        self.assertIs(same, old)
        self.assertFalse(routed)
        new, _, routed = adapted_families([1., 0.], [0.], old, model)
        self.assertTrue(routed)
        self.assertEqual(new["presence_modulation"], "on")
        self.assertEqual(new["modulation"], "chorus")
        self.assertEqual(new["delay_ms"], 375.)
        self.assertEqual(new["mod_rate_hz"], 2.)
        self.assertEqual(old["modulation"], "none")

    def test_adaptation_cli_preserves_numeric_heads_and_qc_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio = np.asarray(.1*np.sin(2*np.pi*220*np.arange(4*SR)/SR)[None, :], np.float32)
            path = Path(tmp)/"note.wav"
            with AudioFile(str(path), "w", SR, 1) as stream:
                stream.write(audio)
            vec, _ = features(audio)
            extra, _ = detail_features(audio)
            n = len(vec)+len(extra)
            model: dict[str, Any] = {
                "version": VERSION, "window_seconds": 4,
                "mean": [0.]*len(vec), "scale": [1.]*len(vec), "features": [],
                "heads": {name: {"method": "rules"} for name in CLASSES},
                "numeric": {name: {"method": "rules", "min": -12000., "max": 12000.}
                            for name in NUMERIC},
                "detail": {"version": 1, "mean": [0.]*n, "scale": [1.]*n,
                           "heads": {"delay_ms": {"method": "constant", "value": 375.,
                                                  "min": 70., "max": 700.}}},
            }
            old = analyze(path, 0, 4, model, bpm=120)
            model["real_family_detail"] = {
                "version": 1, "input": "raw", "representation": "ridge",
                "mean": [0.]*n, "scale": [1.]*n, "gate_weights": [1.]+[0.]*n,
                "threshold": 2., "class_mode": "single",
                "single_classes": ["none", *FAMILIES],
                "single_weights": [[0., 0., 0., 1., 0.]]+[[0.]*5]*n,
                "subtypes": {"delay": {"classes": ["on"], "weights": [[1.]]+[[0.]]*n}},
            }
            unchanged = analyze(path, 0, 4, model, bpm=120)
            self.assertFalse(unchanged["measurements"]["real_family_route_active"])
            self.assertEqual(unchanged["estimates"], old["estimates"])
            self.assertEqual(unchanged["quad_cortex"], old["quad_cortex"])
            model["real_family_detail"]["threshold"] = .5
            changed = analyze(path, 0, 4, model, bpm=120)
            self.assertTrue(changed["measurements"]["real_family_route_active"])
            self.assertEqual(changed["estimates"]["delay_ms"], 375.)
            self.assertEqual(changed["estimates"]["delay_note_candidate"], "dotted eighth")
            self.assertEqual(changed["quad_cortex"]["status"], "pending_user_listening")

    def test_normalization_removes_only_broad_spectral_envelope(self) -> None:
        vector = [0.]*60
        for i in range(12):
            vector[8+3*i] = 2*i-8
        a = family_vector(vector, [1., 2.], "shape")
        self.assertTrue(np.allclose(a[8+3*np.arange(12)], 0))
        self.assertEqual(a[-2:].tolist(), [1., 2.])
        self.assertEqual(vector[8], -8)


if __name__ == "__main__":
    unittest.main()
