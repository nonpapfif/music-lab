from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pedalboard as pb

from guitar_tone_features import GROUPS, RATE, distance, profile
from guitar_tone_lookup import rank_captures
from guitar_tone_match import (
    Settings,
    choose_probe,
    estimate,
    from_estimates,
    main,
    output_channels,
    prepare_di,
    qc_candidates,
    read,
    search,
    sha,
    write,
)
from quad_cortex.qc_catalog import load_catalog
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

    def test_manual_lookup_reports_used_duration_and_ambiguous_plugin(self) -> None:
        x = dry()[:, :RATE*3//2]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write(folder/"short.wav", x)
            manifest = folder/"short.json"
            rows = [{"device": "Harmonic Tremolo", "settings": {}, "path": "short.wav",
                     "start_s": 0., "duration_s": 4.}]
            manifest.write_text(json.dumps({"schema": 1, "captures": rows}))
            catalog = load_catalog()
            for rows_in_order in (catalog, catalog[::-1]):
                with patch("guitar_tone_lookup.load_catalog", return_value=rows_in_order):
                    ranked, _ = rank_captures(x, manifest, (1.,)*5)
                self.assertEqual(ranked[0]["duration_s"], 1.5)
                self.assertIsNone(ranked[0]["required_plugin"])

    def test_plugin_only_collision_does_not_depend_on_catalog_order(self) -> None:
        x = dry()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write(folder/"clean.wav", x)
            manifest = folder/"captures.json"
            rows = [{"device": "Clean Amp", "settings": {}, "path": "clean.wav",
                     "start_s": 0., "duration_s": 2.}]
            manifest.write_text(json.dumps({"schema": 1, "captures": rows}))
            catalog = load_catalog()
            plugins = []
            for order in (catalog, catalog[::-1]):
                with patch("guitar_tone_lookup.load_catalog", return_value=order):
                    ranked, _ = rank_captures(x, manifest, (1.,)*5)
                plugins.append(ranked[0]["required_plugin"])
            self.assertEqual(plugins, [None, None])

    def test_known_original_di_is_excluded_before_library_ranking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            original = np.tile(dry(), (1, 2))
            alternate = np.asarray(pb.LowpassFilter(cutoff_frequency_hz=300)(
                original, RATE), np.float32)
            write(folder/"original.wav", original)
            write(folder/"reference.wav", np.asarray(original*.4, np.float32))
            write(folder/"alternate.wav", alternate)
            manifest = folder/"library.json"
            rows = [{"id": "source", "path": "original.wav"},
                    {"id": "other", "path": "alternate.wav"}]
            manifest.write_text(json.dumps(rows))
            ref = read(folder/"reference.wav", 1., 2.)
            self.assertNotEqual(sha(folder/"reference.wav"), sha(folder/"original.wav"))
            self.assertEqual(choose_probe(ref, manifest, 2.)[0], folder/"original.wav")
            self.assertEqual(choose_probe(ref, manifest, 2., reference_di_id="source")[0],
                             folder/"alternate.wav")
            (folder/"alias.wav").write_bytes((folder/"original.wav").read_bytes())
            rows.append({"id": "alias", "path": "alias.wav"})
            manifest.write_text(json.dumps(rows))
            self.assertEqual(choose_probe(ref, manifest, 2., excluded_hashes=frozenset(
                [sha(folder/"original.wav")]))[0], folder/"alternate.wav")
            rows.pop(1)
            manifest.write_text(json.dumps(rows))
            with self.assertRaisesRegex(ValueError, "No usable DI"):
                choose_probe(ref, manifest, 2., excluded_hashes=frozenset(
                    [sha(folder/"original.wav")]))
            manifest.write_text(json.dumps([{"path": "original.wav"}]))
            with self.assertRaisesRegex(ValueError, "needs an id"):
                choose_probe(ref, manifest, 2., reference_di_id="source")

    def test_manual_lookup_honours_explicit_di(self) -> None:
        x = dry()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            dark = np.asarray(pb.LowpassFilter(cutoff_frequency_hz=300)(x, RATE), np.float32)
            write(folder/"p2.wav", x)
            write(folder/"p5.wav", dark)
            manifest = folder/"lookup.json"
            rows = [{"device": "Brit 2203", "settings": {"Gain": 3.},
                     "path": f"{di}.wav", "di": di, "start_s": 0., "duration_s": 2.}
                    for di in ("p2", "p5")]
            manifest.write_text(json.dumps({"schema": 1, "captures": rows}))
            all_ranked, _ = rank_captures(dark, manifest, (1.,)*5)
            self.assertEqual(all_ranked[0]["di"], "p5")
            ranked, audio = rank_captures(dark, manifest, (1.,)*5, input_id="p2")
            self.assertEqual([r["di"] for r in ranked], ["p2"])
            self.assertLess(distance(profile(x), profile(audio), (1.,)*5), .001)
            with self.assertRaisesRegex(ValueError, "No manual QC captures for DI p3"):
                rank_captures(dark, manifest, (1.,)*5, input_id="p3")

    def _mock_renderer(self, folder: Path) -> Mock:
        renderer = Mock()
        renderer.path = folder/"Nolly.component"
        binary = renderer.path/"Contents"/"MacOS"/"Archetype Nolly X"
        binary.parent.mkdir(parents=True)
        binary.write_bytes(b"test renderer")
        renderer.plugin.parameters = {}
        renderer.readback = {}
        renderer.factory = {}
        renderer.render.side_effect = lambda audio, settings: audio
        renderer.factory_audio.side_effect = lambda audio: audio
        renderer.actual_settings.side_effect = lambda settings: settings
        return renderer

    def test_normal_cli_records_common_real_window_and_model_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write(folder/"reference.wav", np.tile(dry(), (1, 2)))
            write(folder/"long.wav", np.asarray(np.tile(dry(), (1, 2))*.5, np.float32))
            write(folder/"short.wav", np.asarray(dry()*.7, np.float32))
            model = folder/"model.json"
            model.write_text(json.dumps({"window_seconds": 4}))
            renderer = self._mock_renderer(folder)
            for label, start, duration, di in (
                    ("short_reference", 1.5, 2.5, "long.wav"),
                    ("short_di", 0., 2., "short.wav")):
                with self.subTest(label=label), patch("guitar_tone_match.Renderer",
                                                      return_value=renderer), patch(
                    "guitar_tone_match.estimate",
                    side_effect=lambda p, s, d, m: estimate(p, s, d, None),
                ) as est, patch("sys.argv", [
                    "guitar_tone_match", str(folder/"reference.wav"), str(folder/label),
                    "--di", str(folder/di), "--start", str(start), "--budget", "1",
                    "--model", str(model)]):
                    main()
                    receipt = json.loads((folder/label/"match.json").read_text())
                    self.assertEqual(receipt["duration_s"], duration)
                    self.assertEqual(receipt["requested_duration_s"], 4.)
                    self.assertIs(receipt["model_window_matches"], False)
                    self.assertEqual(est.call_args.args[2], duration)
                    for name in ("reference", "initial", "matched", "default"):
                        self.assertEqual(read(folder/label/f"{name}.wav", 0., 20.).shape[1],
                                         round(duration*RATE))

    def test_normal_cli_library_provenance_is_unverified(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            x = np.tile(dry(), (1, 2))
            write(folder/"original.wav", x)
            write(folder/"reference.wav", np.asarray(x*.4, np.float32))
            write(folder/"other.wav", np.asarray(pb.LowpassFilter(cutoff_frequency_hz=300)(
                x, RATE), np.float32))
            manifest = folder/"library.json"
            manifest.write_text(json.dumps([{"id": "original", "path": "original.wav"},
                                            {"id": "other", "path": "other.wav"}]))
            renderer = self._mock_renderer(folder)
            exclusion = ["--reference-di-id", "original",
                         "--reference-di-sha256", sha(folder/"original.wav")]
            for name, extra in (("unknown", []), ("excluded", exclusion)):
                with self.subTest(name=name), patch("guitar_tone_match.Renderer",
                                                     return_value=renderer), patch("sys.argv", [
                    "guitar_tone_match", str(folder/"reference.wav"), str(folder/name),
                    "--probe-library", str(manifest), "--duration", "2", "--budget", "1",
                    *extra]):
                    main()
                    receipt = json.loads((folder/name/"match.json").read_text())
                    self.assertEqual(receipt["probe_mode"], "library_di")
                    self.assertEqual(receipt["probe_independence"], "unverified")
                    expected = "original.wav" if name == "unknown" else "other.wav"
                    self.assertEqual(Path(receipt["di"]).name, expected)
                    self.assertEqual(receipt["reference_di_exclusion"]["id"],
                                     None if name == "unknown" else "original")
            with patch("sys.argv", [
                "guitar_tone_match", str(folder/"reference.wav"), str(folder/"rejected"),
                "--di", str(folder/"original.wav"), "--duration", "2",
                "--reference-di-sha256", sha(folder/"original.wav"),
            ]), self.assertRaises(SystemExit) as caught:
                main()
            self.assertEqual(caught.exception.code, 2)
            self.assertFalse((folder/"rejected").exists())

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
