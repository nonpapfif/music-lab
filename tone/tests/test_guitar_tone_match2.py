from __future__ import annotations

import csv
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from dataclasses import replace
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from guitar_tone_features import RATE, distance, profile
from guitar_tone_match import Settings, normalize, sha, write
from guitar_tone_match2 import (
    Rig,
    RigRenderer,
    envelope,
    from_v1,
    main,
    power_spectrum,
    prescreen,
    qc_candidates2,
    search2,
    to_v1,
)
from guitar_tone_rigs import (
    EQ_FREQUENCIES,
    FAMILIES,
    HPFS,
    LPFS,
    CabLibrary,
    SilentRenderError,
    amp_values,
    convolve,
    fit_eq,
)
from guitar_tone_rigs import (
    main as cabs_main,
)


def dry() -> np.ndarray:
    return np.asarray(np.random.default_rng(19).normal(0., .05, (1, RATE)), np.float32)


def library() -> CabLibrary:
    irs = np.zeros((2, 1024), np.float32)
    irs[0, 0] = 1.
    irs[1, :8] = 1./8
    return CabLibrary(
        irs,
        [dict(cab="nolly:Crunch", mic="Dynamic 57", position=.4, distance=.1),
         dict(cab="cory:Clean", mic="Ribbon 121", position=.5, distance=.2)],
        np.zeros((9, len(EQ_FREQUENCIES))), np.zeros((len(HPFS), len(EQ_FREQUENCIES))),
        np.zeros((len(LPFS), len(EQ_FREQUENCIES))), {})


class Tone2Tests(unittest.TestCase):
    def test_convolution_identity_and_delay(self) -> None:
        audio = dry()
        np.testing.assert_allclose(convolve(audio, np.array([1.])), audio, atol=1e-7)
        shifted = convolve(audio, np.array([0., 0., 1.]))
        np.testing.assert_allclose(shifted[:, 2:], audio[:, :-2], atol=1e-7)
        np.testing.assert_allclose(shifted[:, :2], 0., atol=1e-7)

    def test_eq_additivity_fit_and_clip(self) -> None:
        lib = library()
        rng = np.random.default_rng(22)
        lib.slopes = rng.normal(size=lib.slopes.shape)
        a = (1.,)*9
        b = (2.,)*9
        np.testing.assert_allclose(lib.eq_response(a, HPFS[0], LPFS[0])*3,
                                   lib.eq_response(b, HPFS[0], LPFS[0])+
                                   lib.eq_response(a, HPFS[0], LPFS[0]))
        matrix = rng.normal(size=(12, 9))
        truth = np.linspace(-4., 4., 9)
        residual = matrix@truth
        np.testing.assert_allclose(fit_eq(matrix, residual, .00001), truth, atol=.5)
        self.assertEqual(fit_eq(matrix, residual, float("inf")), (0.,)*9)
        self.assertEqual(fit_eq(np.eye(9), np.ones(9)*100, 0.), (12.,)*9)

    def test_screen_planted_ir_first(self) -> None:
        lib = library()
        di = dry()
        target = envelope(power_spectrum(convolve(di, lib.irs[1])))
        ir_power = abs(np.fft.rfft(lib.irs, 8192, axis=1))**2
        self.assertEqual(int(prescreen(di, target, ir_power, np.arange(2))[0]), 1)

    def test_search_screen_budget_and_sensitivity(self) -> None:
        di = dry()
        lib = library()
        renderer = RigRenderer(lib, di)
        renderer.amp.render = lambda di, rig: di  # type: ignore[method-assign]
        renderer.post.render = lambda audio, rig, **kw: audio  # type: ignore[method-assign]

        def fit(renderer: RigRenderer, audio: np.ndarray, rig: Rig, *args: object
                ) -> tuple[Rig, np.ndarray, float]:
            planted = replace(rig, cab="cory:Clean", mic="Ribbon 121",
                              position=.5, distance=.2)
            return planted, audio, .0 if rig.family == "cory:Clean" else .5

        with patch("guitar_tone_match2.linear_fit", side_effect=fit):
            rig, _, trace = search2(di, di, Rig(), renderer, float("inf"), 1, 60)
        self.assertEqual(rig.family, "cory:Clean")
        self.assertEqual(rig.cab, "cory:Clean")
        self.assertEqual(trace[0]["phase"], "v1_start")
        self.assertTrue(any(t["phase"] == "v1_fixed_cab" for t in trace))
        self.assertLessEqual(trace[-1]["au_renders"], 60)
        sensitivity = [t for t in trace if t["phase"] == "sensitivity"]
        self.assertTrue(sensitivity)
        self.assertTrue(all(t["skipped"] for t in sensitivity
                            if t["family"] == "cory:Clean"))

    def test_real_linear_fit_with_fake_amp_finds_planted_family_and_cab(self) -> None:
        di = dry()
        lib = library()
        reference = normalize(convolve(di, lib.irs[1]), .1)
        renderer = RigRenderer(lib, reference)

        def fake_amp(di: np.ndarray, rig: Rig) -> np.ndarray:
            return di if rig.family == "cory:Clean" else np.asarray(
                .1*np.sign(di), np.float32)

        renderer.amp.render = fake_amp  # type: ignore[method-assign]
        renderer.post.render = lambda audio, rig, **kw: audio  # type: ignore[method-assign]
        rig, audio, trace = search2(reference, di, Rig(), renderer, float("inf"), 1, 40)
        self.assertEqual(rig.family, "cory:Clean")
        self.assertEqual(rig.cab, "cory:Clean")
        self.assertLess(distance(profile(reference), profile(audio), (1.,)*5), 1e-6)
        self.assertLessEqual(trace[-1]["au_renders"], 40)

    def test_silent_candidate_reloaded_once_rejected_and_budgeted(self) -> None:
        di = dry()
        lib = library()
        reference = normalize(convolve(di, lib.irs[1]), .1)
        renderer = RigRenderer(lib, reference)
        calls = 0

        def fake_amp(di: np.ndarray, rig: Rig) -> np.ndarray:
            nonlocal calls
            if rig.family == "tim:Cherubs I" and rig.gain == 25.:
                calls += 1
                raise SilentRenderError("silent zero-volume test")
            return di if rig.family == "cory:Clean" else np.asarray(.1*np.sign(di), np.float32)

        renderer.amp.render = fake_amp  # type: ignore[method-assign]
        renderer.post.render = lambda audio, rig, **kw: audio  # type: ignore[method-assign]
        rig, _, trace = search2(reference, di, Rig(), renderer, float("inf"), 1, 45)
        self.assertEqual(rig.family, "cory:Clean")
        self.assertEqual(calls, 2)
        self.assertTrue(any(t["phase"] == "silent_reload_failed" for t in trace))
        self.assertTrue(any(t["phase"] == "rejected_silent" for t in trace))
        self.assertLessEqual(trace[-1]["au_renders"], 45)

    def test_parameter_names_and_section_switches(self) -> None:
        fixture = Path(__file__).parent/"fixtures/guitar_tone2_parameter_names.json"
        names = json.loads(fixture.read_text())
        self.assertEqual(len(FAMILIES), 12)
        for family, info in FAMILIES.items():
            plugin = SimpleNamespace(parameters=names[info.plugin])
            values = amp_values(plugin, Rig(family=family))
            self.assertFalse(set(values)-set(names[info.plugin]), family)
            self.assertNotIn("active_pre_fx_section", values)
            self.assertNotIn("active_post_fx_section", values)

    def test_same_name_raw_mic_members_reload_independently(self) -> None:
        lib = library()
        lib.rows = [
            dict(cab="nolly:Crunch", mic="Dynamic 57", mic_raw=0., position=.4, distance=.1),
            dict(cab="nolly:Crunch", mic="Dynamic 57", mic_raw=.5, position=.4, distance=.1),
        ]
        renderer = RigRenderer(lib, dry())
        rig = Rig(position=.4, distance=.1)
        self.assertEqual(renderer.nearest(rig), 1)
        self.assertEqual(renderer.nearest(replace(rig, mic_raw=0.)), 0)
        self.assertEqual(renderer.nearest(replace(rig, mic_raw=.5)), 1)
        with self.assertRaisesRegex(ValueError, "raw microphone member"):
            renderer.nearest(replace(rig, mic_raw=.8))

    def test_projection(self) -> None:
        settings = Settings(gain=34., position=.6, delay_mix=40.)
        self.assertEqual(to_v1(from_v1(settings)), settings)
        self.assertNotEqual(to_v1(Rig(family="tim:Roses", cab="none")).amp, "Clean")

    def test_mapping_uses_plugin_qualified_names(self) -> None:
        licenses = {"nolly": "Archetype: Nolly X", "cory": "Archetype: Cory Wong X",
                    "tim": "Archetype: Tim Henson X"}
        fixture = Path(__file__).parent/"fixtures/guitar_tone2_qc_names.csv"
        with fixture.open() as f:
            rows = [(r["QC Block"], r["Required Plugin"]) for r in csv.DictReader(f)]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            sheet = directory/"QC_4.1.1_Plugins.csv"
            sheet.write_bytes(fixture.read_bytes())
            (directory/"Devices.csv").write_text("Name\nVintage Chorus\n")
            rig = Rig(family="cory:Clean", cab="tim:Cherubs", chorus_mix=30.,
                      comp=40., drive=40., eq=(1.,)*9, delay_mix=30., reverb_mix=40.)
            result = qc_candidates2(rig, directory)
            cab = next(b for b in result["blocks"] if b["name"] == "Cab 1")
            self.assertEqual(cab["required_plugin"], licenses["tim"])
            self.assertTrue(all((b["name"], b["required_plugin"]) in rows
                                or b["name"] == "Vintage Chorus" for b in result["blocks"]))
            sheet.write_text("QC Block,Required Plugin\n")
            with self.assertRaisesRegex(ValueError, "Missing QC block"):
                qc_candidates2(rig, directory)

    def test_cli_excludes_original_and_reference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            ref = directory/"reference.wav"
            original = directory/"original.wav"
            write(ref, dry())
            write(original, np.asarray(dry()*.3, np.float32))
            args = ["tone2", str(ref), str(directory/"out"),
                    "--cab-irs", str(directory/"missing.npz")]
            for opts in (["--di", str(ref)], ["--di", str(original), "--reference-di-sha256",
                                            sha(original)]):
                with patch("sys.argv", args+opts), self.assertRaises(SystemExit):
                    main()
            with patch("sys.argv", args[:3]+["--di", str(original)]):
                with self.assertRaises(SystemExit):
                    main()

    def test_cli_validates_all_qc_names_before_search(self) -> None:
        fixture = Path(__file__).parent/"fixtures/guitar_tone2_qc_names.csv"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sheet = root/"sheet"
            ref, di, asset = root/"ref.wav", root/"di.wav", root/"asset.npz"
            write(ref, dry())
            write(di, np.flip(dry(), axis=1))
            asset.write_bytes(b"fixture")
            args = ["tone2", str(ref), str(root/"out"), "--cab-irs",
                    str(asset), "--di", str(di), "--qc-sheet", str(sheet)]
            with (patch("guitar_tone_match2.search2",
                        side_effect=AssertionError("Search before QC validation")) as search,
                  patch("guitar_tone_match2.RigRenderer") as renderer,
                  patch("guitar_tone_match2.Renderer"),
                  patch("guitar_tone_match2.CabLibrary.load", return_value=library()),
                  patch("guitar_tone_match2.estimate", return_value={}),
                  patch("guitar_tone_match2.from_estimates", return_value=Settings()),
                  patch("sys.argv", args)):
                for kind in ("missing", "columns", "unselected amp", "unselected chorus"):
                    if kind == "columns":
                        sheet.mkdir()
                        (sheet/"QC_4.1.1_Plugins.csv").write_text("wrong,headers\n")
                    elif kind == "unselected amp":
                        (sheet/"QC_4.1.1_Plugins.csv").write_text(
                            fixture.read_text().replace(
                                "Acoustic Amp,Archetype: Tim Henson X\n", ""))
                        (sheet/"Devices.csv").write_text("Name\nVintage Chorus\n")
                    elif kind == "unselected chorus":
                        (sheet/"QC_4.1.1_Plugins.csv").write_bytes(fixture.read_bytes())
                        (sheet/"Devices.csv").write_text("Name\nOther Chorus\n")
                    stderr = StringIO()
                    with redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                        main()
                    self.assertEqual(error.exception.code, 1)
                    self.assertIn("QC", stderr.getvalue())
                    self.assertFalse((root/"out").exists())
                search.assert_not_called()
                renderer.assert_not_called()

    def test_cli_input_failures_have_clear_errors_and_no_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref, di, silent = (root/f"{name}.wav" for name in ("ref", "di", "silent"))
            write(ref, dry())
            write(di, np.flip(dry(), axis=1))
            write(silent, np.zeros_like(dry()))
            corrupt = root/"corrupt.npz"
            corrupt.write_bytes(b"not an npz")
            existing = root/"existing"
            existing.mkdir()
            missing = root/"missing"
            for reference, probe, asset, dest, extra, message in (
                (missing, di, corrupt, root/"out", [], "missing"),
                (ref, missing, corrupt, root/"out", [], "missing"),
                (ref, di, missing, root/"out", [], "missing"),
                (ref, di, corrupt, root/"out", [], "Invalid cabinet asset"),
                (silent, di, corrupt, root/"out", [], "Silent guitar"),
                (ref, silent, corrupt, root/"out", [], "silent"),
                (ref, di, corrupt, existing, [], "Output already exists"),
                (ref, di, corrupt, root/"out", ["--start", "100"], "seek"),
            ):
                args = ["tone2", str(reference), str(dest), "--cab-irs", str(asset),
                        "--di", str(probe), *extra]
                stderr = StringIO()
                with (patch("sys.argv", args), redirect_stderr(stderr),
                      self.assertRaises(SystemExit) as error):
                    main()
                self.assertNotEqual(error.exception.code, 0)
                self.assertIn(message.lower(), stderr.getvalue().lower())
                self.assertNotIn("Traceback", stderr.getvalue())
                self.assertFalse((root/"out").exists())
                self.assertEqual(list(existing.iterdir()), [])
            args = ["tone2", str(ref), str(root/"out"), "--cab-irs", str(corrupt),
                    "--di", str(di), "--model", str(missing)]
            stderr = StringIO()
            with (patch("sys.argv", args), patch("guitar_tone_match2.CabLibrary.load",
                    return_value=library()), redirect_stderr(stderr), self.assertRaises(
                    SystemExit) as error):
                main()
            self.assertEqual(error.exception.code, 1)
            self.assertIn("missing", stderr.getvalue())
            self.assertFalse((root/"out").exists())

    def test_build_cabs_uses_refined_grid_and_rejects_nonpositive_steps(self) -> None:
        with patch("guitar_tone_rigs.build_cab_library") as build:
            args = ["rigs", "build-cabs", "asset.npz"]
            with patch("sys.argv", args):
                cabs_main()
            _, positions, distances, _ = build.call_args.args
            self.assertEqual((len(positions), len(distances)), (11, 7))
            np.testing.assert_allclose(positions, np.linspace(0, 1, 11))
            np.testing.assert_allclose(distances, np.linspace(0, 1, 7))
            build.reset_mock()
            for flag in ("--position-steps", "--distance-steps"):
                for value in ("0", "-1"):
                    with (patch("sys.argv", args+[flag, value]), redirect_stderr(StringIO()),
                          self.assertRaises(SystemExit) as error):
                        cabs_main()
                    self.assertEqual(error.exception.code, 2)
            build.assert_not_called()

    def test_library_exclusion_and_common_window_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref, other, source = (root/f"{n}.wav" for n in ("ref", "other", "source"))
            x = dry()
            write(ref, x)
            write(source, np.tile(np.asarray(x*.3, np.float32), (1, 3)))
            write(other, np.tile(np.flip(x, axis=1), (1, 3)))
            manifest = root/"library.json"
            manifest.write_text(json.dumps([{"id": "source", "path": str(source)},
                                            {"id": "other", "path": str(other)}]))
            sheet = root/"sheet"
            sheet.mkdir()
            fixture = Path(__file__).parent/"fixtures/guitar_tone2_qc_names.csv"
            plugins = sheet/"QC_4.1.1_Plugins.csv"
            plugins.write_bytes(fixture.read_bytes())
            devices = sheet/"Devices.csv"
            devices.write_text("Name\nVintage Chorus\n")
            class FakeV1:
                def render(self, di: np.ndarray, _: Settings) -> np.ndarray:
                    return di

                def factory_audio(self, di: np.ndarray) -> np.ndarray:
                    return di

            def fake_search(ref: np.ndarray, di: np.ndarray, initial: Rig, *args: object
                            ) -> tuple[Rig, np.ndarray, list[dict[str, float]]]:
                # The catalog may disappear during the search. Use the validated snapshot.
                plugins.unlink(missing_ok=True)
                devices.unlink(missing_ok=True)
                return replace(initial, chorus_mix=20.), di.mean(axis=0, keepdims=True), [
                    {"loss": .1}]

            asset = root/"unused.npz"
            asset.write_bytes(b"test")
            lib = library()
            lib.metadata["plugin_hashes"] = {}
            with (patch("guitar_tone_match2.CabLibrary.load", return_value=lib),
                  patch("guitar_tone_match2.Renderer", return_value=FakeV1()),
                  patch("guitar_tone_match2.estimate", return_value={}),
                  patch("guitar_tone_match2.from_estimates", return_value=Settings()),
                  patch("guitar_tone_match2.search2", side_effect=fake_search)):
                args = ["tone2", str(ref), str(root/"library-out"), "--cab-irs", str(asset),
                        "--probe-library", str(manifest), "--reference-di-id", "source",
                        "--qc-sheet", str(sheet)]
                with patch("sys.argv", args):
                    main()
                receipt = json.loads((root/"library-out/match.json").read_text())
                self.assertEqual(receipt["di"], str(other))
                self.assertIn("Vintage Chorus", [b["name"] for b in receipt["qc"]["blocks"]])
                self.assertEqual(len(list((root/"library-out").glob("*.wav"))), 4)
                self.assertEqual(receipt["duration_s"], 1.)
                self.assertEqual((receipt["ridge"], receipt["starts"], receipt["budget"]),
                                 ("strong", 3, 200))
                long_ref = root/"long.wav"
                write(long_ref, np.tile(x, (1, 2)))
                short_di = root/"short.wav"
                write(short_di, np.flip(x, axis=1))
                args = ["tone2", str(long_ref), str(root/"own-out"), "--cab-irs", str(asset),
                        "--di", str(short_di), "--duration", "2"]
                with patch("sys.argv", args):
                    main()
                receipt = json.loads((root/"own-out/match.json").read_text())
                self.assertEqual(receipt["duration_s"], 1.)
                self.assertEqual(receipt["requested_duration_s"], 2.)
                args[2] = str(root/"failed-write")
                with (patch("sys.argv", args), patch("guitar_tone_match2.write",
                        side_effect=OSError("disk write failed")), redirect_stderr(StringIO()),
                      self.assertRaises(SystemExit) as error):
                    main()
                self.assertEqual(error.exception.code, 1)
                self.assertEqual(json.loads((root/"failed-write/match.json").read_text())[
                    "matched"]["chorus_mix"], 20.)

    def test_missing_hash_or_linearity_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"cab.npz"
            for metadata in ({}, {"plugin_hashes": {"nolly": "hash"}},
                             {"linearity_checked": True}):
                np.savez(path, metadata=json.dumps(metadata))
                with patch("guitar_tone_rigs.plugin_hashes", return_value={"nolly": "hash"}):
                    with self.assertRaises(ValueError):
                        CabLibrary.load(path)


if __name__ == "__main__":
    unittest.main()
