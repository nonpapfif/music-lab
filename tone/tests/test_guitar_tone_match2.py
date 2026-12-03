from __future__ import annotations

import csv
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from guitar_tone_features import RATE
from guitar_tone_match import Settings, sha, write
from guitar_tone_match2 import (
    AMP_NAMES,
    CAB_NAMES,
    PRE_NAMES,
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
    amp_values,
    convolve,
    fit_eq,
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

    def test_projection(self) -> None:
        settings = Settings(gain=34., position=.6, delay_mix=40.)
        self.assertEqual(to_v1(from_v1(settings)), settings)
        self.assertNotEqual(to_v1(Rig(family="tim:Roses", cab="none")).amp, "Clean")

    def test_mapping_uses_plugin_qualified_names(self) -> None:
        licenses = {"nolly": "Archetype: Nolly X", "cory": "Archetype: Cory Wong X",
                    "tim": "Archetype: Tim Henson X"}
        rows = [(v, licenses[k.split(":")[0]]) for k, v in AMP_NAMES.items()]
        rows.extend((v, licenses[k.split(":")[0]]) for k, v in CAB_NAMES.items())
        rows.extend((v, licenses[k]) for k, pair in PRE_NAMES.items() for v in pair)
        rows.extend((v, licenses["nolly"]) for v in ("Nolly Graphic-9", "Nolly Delay-2",
                                                    "Nolly Reverb"))
        rows.append(("Cab 1", "Archetype: Rabea X"))
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            sheet = directory/"QC_4.1.1_Plugins.csv"
            with sheet.open("w") as f:
                writer = csv.writer(f)
                writer.writerow(("QC Block", "Required Plugin"))
                writer.writerows(rows)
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
