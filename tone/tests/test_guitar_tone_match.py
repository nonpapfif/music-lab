from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pedalboard as pb

from guitar_tone_features import GROUPS, RATE, distance, profile
from guitar_tone_lookup import rank_captures
from guitar_tone_match import (
    Settings,
    choose_probe,
    from_estimates,
    output_channels,
    prepare_di,
    qc_candidates,
    search,
    write,
)
from research.guitar_tone_evaluate import errors, paired


def dry() -> np.ndarray:
    t = np.arange(2*RATE)/RATE
    return np.asarray([.08*np.sin(2*np.pi*220*t) + .03*np.sin(2*np.pi*660*t)
                       + .02*np.sin(2*np.pi*2200*t)], np.float32)


class ToneMatchTests(unittest.TestCase):
    def test_profile_level_invariance_and_spectral_sensitivity(self) -> None:
        x = dry()
        p = profile(x)
        self.assertTrue(all(np.isfinite(p[g]).all() for g in GROUPS))
        self.assertLess(distance(p, profile(np.asarray(x*.3, np.float32)), (1.,)*5), .001)
        y = pb.LowpassFilter(cutoff_frequency_hz=600)(x, RATE)
        self.assertGreater(distance(p, profile(y), (1.,)*5), .015)
        with self.assertRaises(ValueError):
            profile(np.zeros((1, RATE), np.float32))

    def test_search_is_rendered_deterministic_and_includes_baseline(self) -> None:
        di = prepare_di(dry())

        def render(audio: np.ndarray, settings: Settings) -> np.ndarray:
            return pb.LowpassFilter(cutoff_frequency_hz=settings.gain*30)(audio, RATE)

        initial = replace(Settings(), gain=80.)
        target = render(di, replace(initial, gain=30.))
        best, audio, trace = search(target, di, initial, render, budget=9)
        self.assertEqual(trace[0]["settings"]["gain"], 80.)
        self.assertEqual(len(trace), 9)
        self.assertEqual(best.gain, 30.)
        self.assertLess(distance(profile(target), profile(audio), (1.,)*5), 1e-8)
        self.assertGreater(trace[0]["loss"], trace[-1]["loss"])
        _, _, one = search(target, di, initial, render, budget=1)
        self.assertEqual(len(one), 1)

    def test_preserve_di_level_and_mono_output(self) -> None:
        x = dry()
        y = prepare_di(x, level=None)
        self.assertEqual(y.shape[0], 2)
        np.testing.assert_array_equal(y[0], x[0])
        z = prepare_di(x)
        self.assertGreater(float(np.sqrt(np.mean(z*z))), float(np.sqrt(np.mean(y*y))))
        np.testing.assert_array_equal(output_channels(y, x), x)
        self.assertEqual(output_channels(y, y).shape, y.shape)

    def test_proxy_parameter_projection(self) -> None:
        s = from_estimates({
            "gain": "crunch", "eq": "bright", "cab": "dark", "compression": "on",
            "drive": "overdrive", "modulation": "chorus", "mod_rate_hz": 1.2,
            "delay": "on", "delay_ms": 300., "delay_mix": .3, "delay_feedback": .45,
            "reverb": "hall", "reverb_decay_s": 2.2,
        })
        self.assertEqual(s.amp, "Crunch")
        self.assertEqual(s.treble, 70.)
        self.assertEqual(s.delay_mix, 30.)
        self.assertEqual(s.delay_feedback, 45.)
        self.assertEqual(s.position, .7)

    def test_qc_candidates_license_and_catalog(self) -> None:
        s = replace(Settings(), amp="Lead", cab="Lead", comp=50., drive=30.,
                    delay_mix=20., reverb_mix=40., chorus_mix=50.)
        q = qc_candidates(s, {"lead_amp_gain": 50., "delay_2_mix": 20.})
        self.assertFalse(q["device_parameter_ranges_verified"])
        self.assertEqual([b["name"] for b in q["preferred_licensed_blocks"]], [
            "Nolly Compressor", "Nolly Overdrive-1", "Nolly Lead",
            "Nolly Cab 4 (M) & (ST)", "Nolly Delay-2", "Nolly Reverb", "Vintage Chorus",
        ])
        self.assertEqual(q["preferred_licensed_blocks"][2]["required_plugin"], "Archetype: Nolly X")
        self.assertEqual(q["preferred_licensed_blocks"][2]["au_parameter_readbacks"],
                         {"lead_amp_gain": 50.})
        self.assertIsNone(q["preferred_licensed_blocks"][-1]["required_plugin"])
        self.assertEqual(q["status"], "pending_user_listening")

    def test_measured_lookup_is_actual_audio_and_catalog_validated(self) -> None:
        x = dry()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write(folder/"bright.wav", x)
            dark = np.asarray(pb.LowpassFilter(cutoff_frequency_hz=300)(x, RATE), np.float32)
            write(folder/"dark.wav", dark)
            manifest = folder/"measured.json"
            rows = [{"device": "Brit 2203", "settings": {"Gain": 3.},
                     "path": path, "start_s": 0., "duration_s": 2.}
                    for path in ("bright.wav", "dark.wav")]
            manifest.write_text(json.dumps({"schema": 1, "captures": rows}))
            ranked, audio = rank_captures(dark, manifest, (1.,)*5)
            self.assertEqual(Path(ranked[0]["path"]).name, "dark.wav")
            self.assertLess(distance(profile(dark), profile(audio), (1.,)*5), .001)
            self.assertEqual(ranked[0]["settings"], {"Gain": 3.})
            rows[0]["device"] = "Not a QC model"
            manifest.write_text(json.dumps({"schema": 1, "captures": rows}))
            with self.assertRaises(ValueError):
                rank_captures(dark, manifest, (1.,)*5)
            manifest.write_text(json.dumps({"schema_version": 1, "renders": [
                {"kind": "historical_scene"}]}))
            with self.assertRaisesRegex(ValueError, "historical test scenes"):
                rank_captures(dark, manifest, (1.,)*5)

    def test_probe_library_and_explicit_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            audio = np.tile(dry(), (1, 2))
            write(folder/"dry.wav", audio)
            manifest = folder/"manifest.json"
            manifest.write_text(json.dumps([{"path": str(folder/"dry.wav")}]))
            path, start = choose_probe(audio, manifest, 2.)
            self.assertEqual(path, folder/"dry.wav")
            self.assertEqual(start, 1.)
        truth = replace(Settings(), drive=50., delay_mix=40.)
        self.assertEqual(errors(truth, truth)["drive"], 0.)
        self.assertEqual(errors(Settings(), truth)["drive"], 1.)
        self.assertEqual(errors(Settings(), truth)["delay"], 1.)
        ci = paired([1., 1., 1.], ["a", "a", "b"])
        self.assertEqual(ci["ci95"], [1., 1.])
        self.assertEqual(ci["clusters"], 2)


if __name__ == "__main__":
    unittest.main()
