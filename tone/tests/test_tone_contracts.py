from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

import numpy as np

import guitar_fx as fx
from guitar_tone_features import RATE
from guitar_tone_lookup import rank_captures
from guitar_tone_match import normalize, write
from mantra_presets import build_mantra, harmony_controls, shelf_band_settings
from neural_preset import Node, load
from quad_cortex import qc_control
from quad_cortex.qc_catalog import describe_chain
from quad_cortex.qc_recipes import build_nolly, guitar_chains
from quad_cortex.reamp_dataset import ANALOG_ROUTE, DIGITAL_ROUTE, ReampDataset, sha256

WEIGHTS = (1.0,) * 5


class CaptureContracts(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.manifest = self.root / "manifest.json"
        self.receipt = self.root / "receipt.json"
        rng = np.random.default_rng(123)
        samples = rng.integers(-800, 801, (1, RATE + RATE // 4 + 120))
        self.audio = np.asarray(samples / 4096, dtype=np.float32)
        self.reference = self.audio[:, -RATE:]
        dry = self.asset("dry.wav", -self.audio)
        self.row: dict[str, Any] = {
            "id": "take",
            "kind": "verified_reamp",
            "slot": "8A",
            "input_id": "dry",
            "audio": self.asset("wet.wav", self.audio),
            "blocks": [
                {"name": "Clean Amp", "parameters": {"Gain": "3.2"}},
                {"name": "Cab 1", "parameters": {"Level": "0 dB"}},
            ],
        }
        self.metadata: dict[str, Any] = {
            "route": ANALOG_ROUTE,
            "master": 50,
            "firmware": "4.1.0",
            "cortex_control_version": "4.1.0",
            "catalog_plugin": "Archetype: Rabea X",
            "latency_frames": 120,
            "source_input_sha256": dry["sha256"],
        }
        self.data: dict[str, Any] = {
            "schema_version": 1,
            "inputs": {"dry": dry},
            "renders": [self.row],
            "timing_calibration": {"status": "repeat_shifted"},
        }
        self.sync_receipt()

    def asset(self, name: str, samples: fx.Audio) -> dict[str, Any]:
        path = self.root / name
        write(path, samples)
        return dict(
            path=name,
            sha256=sha256(path),
            frames=samples.shape[1],
            sample_rate=RATE,
            channels=samples.shape[0],
        )

    def save(self) -> None:
        self.manifest.write_text(json.dumps(self.data))

    def sync_receipt(self) -> None:
        observed = dict(self.metadata, slot=self.row["slot"], blocks=self.row["blocks"])
        self.receipt.write_text(json.dumps(observed))
        self.row["capture"] = dict(
            self.metadata,
            readback_verified=True,
            readback_receipt=self.receipt.name,
            readback_receipt_sha256=sha256(self.receipt),
        )
        self.save()

    def digital(self, samples: fx.Audio, reduction: str) -> None:
        raw = self.asset("raw.wav", samples)
        self.data["measurement_route"] = DIGITAL_ROUTE
        self.data["inputs"]["dry"].update(logic_start_frame=0, logic_source_sha256="a" * 64)
        self.metadata.update(
            route=DIGITAL_ROUTE,
            raw_stereo=raw["path"],
            raw_stereo_sha256=raw["sha256"],
            channel_reduction=reduction,
            crop_start_frame=0,
            duration_frames=self.audio.shape[1],
            source_sha256="a" * 64,
        )
        self.sync_receipt()

    def test_verified_lookup_preserves_plugin_order_timing_and_exact_crop(self) -> None:
        ranked, samples = rank_captures(self.reference, self.manifest, WEIGHTS)
        self.assertEqual(len(ranked), 1)
        best = ranked[0]
        self.assertEqual(best["required_plugin"], self.metadata["catalog_plugin"])
        self.assertEqual(best["ordered_blocks"], self.row["blocks"])
        self.assertEqual(best["input_sha256"], self.metadata["source_input_sha256"])
        self.assertEqual(best["sha256"], self.row["audio"]["sha256"])
        self.assertEqual(
            best["capture_context"]["timing_calibration"], self.data["timing_calibration"]
        )
        self.assertEqual((best["start_s"], best["duration_s"]), (0.25 + 120 / RATE, 1.0))
        np.testing.assert_array_equal(samples, normalize(self.reference, 0.1))

    def test_verified_lookup_needs_one_specific_di(self) -> None:
        self.data["inputs"]["alias"] = self.data["inputs"]["dry"]
        self.data["renders"].append(dict(self.row, id="other", input_id="alias"))
        self.save()
        with self.assertRaisesRegex(ValueError, "Select --qc-lookup-input"):
            rank_captures(self.reference, self.manifest, WEIGHTS)
        with self.assertRaisesRegex(ValueError, "No verified reamps"):
            rank_captures(self.reference, self.manifest, WEIGHTS, input_id="absent")
        ranked, _ = rank_captures(self.reference, self.manifest, WEIGHTS, input_id="alias")
        self.assertEqual([(r["di"], r["render_id"]) for r in ranked], [("alias", "other")])

    def test_matching_receipt_cannot_certify_incompatible_plugin_or_unknown_cab(self) -> None:
        with patch.dict(self.metadata, catalog_plugin="Archetype: Nolly X"):
            self.sync_receipt()
            with self.assertRaisesRegex(ValueError, "plugin identity"):
                rank_captures(self.reference, self.manifest, WEIGHTS)
        self.row["blocks"][1]["name"] = "Uncatalogued cabinet"
        self.sync_receipt()
        with self.assertRaisesRegex(ValueError, "Unknown QC catalog block"):
            rank_captures(self.reference, self.manifest, WEIGHTS)

    def test_manual_context_is_not_a_verified_plugin_receipt(self) -> None:
        row = dict(
            device="Clean Amp",
            settings={},
            path="wet.wav",
            start_s=0,
            duration_s=1,
            context=self.metadata,
        )
        self.manifest.write_text(json.dumps({"schema": 1, "captures": [row]}))
        ranked, _ = rank_captures(self.reference, self.manifest, WEIGHTS)
        self.assertIsNone(ranked[0]["required_plugin"])
        self.assertIn("unverified", ranked[0]["basis"])

    def test_manual_invalid_windows_and_test_only_data_never_read_audio(self) -> None:
        with patch("guitar_tone_lookup.read") as read:
            for edit in ({"test_only": True}, {"start_s": -1}, {"duration_s": 21}):
                row = dict(path="wet.wav", start_s=0, duration_s=1) | edit
                self.manifest.write_text(json.dumps({"schema": 1, "captures": [row]}))
                with self.subTest(edit=edit), self.assertRaises(ValueError):
                    rank_captures(self.reference, self.manifest, WEIGHTS)
            read.assert_not_called()

    def test_missing_loader_is_distinct_from_a_missing_loader_dependency(self) -> None:
        for name, error in (
            ("quad_cortex.reamp_dataset", RuntimeError),
            ("numpy", ModuleNotFoundError),
        ):
            missing = ModuleNotFoundError(name=name)
            with (
                self.subTest(name=name),
                patch("guitar_tone_lookup.importlib.import_module", side_effect=missing),
            ):
                with self.assertRaises(error):
                    rank_captures(self.reference, self.manifest, WEIGHTS)

    def test_manifest_schema_and_nonempty_selection_are_required(self) -> None:
        for document, limit, reason in (
            ({"schema": 2}, 1, "schema"),
            ({"schema": 1, "captures": []}, 1, "No QC capture rows"),
            (self.data, 0, "Limit must be positive"),
        ):
            self.manifest.write_text(json.dumps(document))
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                rank_captures(self.reference, self.manifest, WEIGHTS, limit=limit)

    def test_one_frame_short_after_alignment_fails(self) -> None:
        self.metadata["latency_frames"] += 1
        self.sync_receipt()
        with self.assertRaisesRegex(ValueError, "Too short after latency adjustment"):
            rank_captures(self.reference, self.manifest, WEIGHTS)

    def test_receipt_hash_and_verification_are_independent_requirements(self) -> None:
        for field, value, reason in (
            ("readback_verified", 1, "verified readback"),
            ("latency_frames", True, "Calibration latency"),
            ("readback_receipt_sha256", "0" * 64, "receipt hash mismatch"),
        ):
            with self.subTest(field=field), patch.dict(self.row["capture"], {field: value}):
                self.save()
                with self.assertRaisesRegex(ValueError, reason):
                    ReampDataset(self.manifest)

    @unittest.expectedFailure
    def test_explicit_analog_receipt_latency_must_agree_with_lookup_crop(self) -> None:
        self.row["capture"]["latency_frames"] += 1
        self.save()
        with self.assertRaises(ValueError):
            ReampDataset(self.manifest)

    def test_digital_receipt_binds_latency_and_channel_reduction(self) -> None:
        self.digital(np.vstack([self.audio + 0.125, self.audio - 0.125]), "mean")
        np.testing.assert_array_equal(ReampDataset(self.manifest).read("take"), self.audio)
        for key, value in (("latency_frames", 121), ("channel_reduction", "identical_left")):
            with self.subTest(key=key), patch.dict(self.row["capture"], {key: value}):
                self.save()
                with self.assertRaisesRegex(ValueError, "Digital capture provenance"):
                    ReampDataset(self.manifest)

    def test_rehashed_raw_stereo_must_still_explain_mono_samples(self) -> None:
        stereo = np.vstack([self.audio, -self.audio])
        for reduction, reason in (("mean", "mono waveform"), ("identical_left", "not identical")):
            self.digital(stereo, reduction)
            with self.subTest(reduction=reduction), self.assertRaisesRegex(ValueError, reason):
                ReampDataset(self.manifest).read("take")

    def test_duplicate_recordings_are_not_an_exact_lookup(self) -> None:
        self.data["renders"].append(dict(self.row, id="repeat"))
        self.save()
        dataset = ReampDataset(self.manifest)
        first, second = dataset.candidates("dry", "Clean Amp", "Cab 1")
        self.assertNotEqual(first.id, second.id)
        with self.assertRaisesRegex(KeyError, "found 2"):
            dataset.lookup("dry", self.metadata["source_input_sha256"], first.blocks)
        with self.assertRaises(KeyError):
            dataset.candidates("absent", "Clean Amp")

    def test_invalid_recording_metadata_is_rejected_on_load(self) -> None:
        for key, value, reason in (
            ("frames", True, "frame count"),
            ("sha256", "not a digest", "SHA-256"),
            ("channels", 2, "mono"),
            ("sample_rate", 44100, "48 kHz"),
        ):
            with self.subTest(key=key), patch.dict(self.row["audio"], {key: value}):
                self.save()
                with self.assertRaisesRegex(ValueError, reason):
                    ReampDataset(self.manifest)

    def test_historical_row_never_becomes_a_candidate(self) -> None:
        self.row.update(kind="historical_scene", blocks=[], capture={"readback_verified": False})
        self.save()
        dataset = ReampDataset(self.manifest)
        self.assertEqual(dataset.candidates("dry", "Clean Amp"), [])
        with self.assertRaisesRegex(ValueError, "test-only"):
            dataset.read("take")
        self.assertEqual(dataset.read("take", allow_historical=True).shape, self.audio.shape)


class OfflinePlanContracts(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.assets = guitar_chains("Draft", {"gain": "medium"}, 0.1, 8.0, None)

    def test_plan_cli_writes_matching_unverified_json_and_text(self) -> None:
        output = self.root / "plan"
        args = ["qc_control", "plan", str(output), "--name", "Draft"]
        with patch("sys.argv", args), patch("builtins.print"), patch("subprocess.run") as run:
            qc_control.main()
            run.assert_not_called()
        report = json.loads((output / "Generation.json").read_text())
        self.assertFalse(report["hardware_verified"])
        self.assertFalse(report["human_listening_verified"])
        self.assertEqual(report["assets"], json.loads(json.dumps(self.assets)))
        self.assertIn("Brit 2203", (output / "Quad Cortex Settings.md").read_text())

    def test_saved_profile_preserves_amp_controls_and_adds_requested_space(self) -> None:
        settings = {"selectedAmp": "1", "crunchGain": "0.26", "crunchBass": "0.41"}
        profile = {"title": "Demo", "guitar": {"d": {"name": "Dry", "settings": settings}}}
        rows = guitar_chains("Demo", {"space": "room", "echo": "on"}, 0.2, 5, profile)
        blocks = rows[0]["blocks"]
        self.assertEqual(
            [b["name"] for b in blocks],
            ["Green 808", "Brit 2203", "212 Zila Fatboy V30 '02", "Digital Delay", "Room"],
        )
        self.assertEqual(blocks[1]["settings"], {"Gain": 2.6, "Bass": 4.1})

    def test_plugin_only_block_does_not_replace_an_existing_report(self) -> None:
        target = self.root / "chain.md"
        target.write_text("previous")
        self.assets[0]["blocks"].append({"name": "Nolly Lead", "settings": {}})
        with self.assertRaisesRegex(ValueError, "Expected a native device"):
            describe_chain(target, self.assets)
        self.assertEqual(target.read_text(), "previous")

    @unittest.expectedFailure
    def test_native_phaser_is_not_hidden_by_same_named_plugin(self) -> None:
        self.assets[0]["blocks"].append({"name": "Phaser", "settings": {}})
        target = self.root / "chain.md"
        describe_chain(target, self.assets)
        self.assertIn("Phaser", target.read_text())

    def test_launch_failure_timeout_and_bad_result_have_distinct_receipts(self) -> None:
        malformed = subprocess.CompletedProcess([], 2, "partial json", "stopped")
        for label, outcome, status in (
            ("launch", FileNotFoundError("missing"), "failed"),
            ("timeout", subprocess.TimeoutExpired("fake", 1), "unknown"),
            ("parse", malformed, "unknown"),
        ):
            folder = self.root / label
            folder.mkdir()
            report = folder / "Generation.json"
            report.write_text(json.dumps({"channel": "QC", "assets": self.assets}))
            with self.subTest(label=label), patch("subprocess.run", side_effect=[outcome]):
                qc_control.apply_native_qc(folder, Path("fake"), slots=["8B"], verify_via="8C")
                saved = json.loads(report.read_text())
                self.assertFalse(saved["hardware_verified"])
                native = saved["native_qc"]
                self.assertEqual(native["status"], status)
                if label == "parse":
                    self.assertEqual(
                        (native["stdout"], native["stderr"]), ("partial json", "stopped")
                    )
                    self.assertEqual(native["exit_code"], 2)

    def test_wrong_channel_or_uncertain_report_never_launches(self) -> None:
        report = self.root / "Generation.json"
        variants: list[dict[str, Any]] = [
            {"channel": "AU"},
            {"hardware_verified": None},
            {"assets": []},
        ]
        for invalid in variants:
            report.write_text(json.dumps({"channel": "QC", "assets": self.assets} | invalid))
            before = report.read_bytes()
            with self.subTest(invalid=invalid), patch("subprocess.run") as run:
                with self.assertRaises(ValueError):
                    qc_control.apply_native_qc(
                        self.root, Path("fake"), slots=["8B"], verify_via="8C"
                    )
                run.assert_not_called()
                self.assertEqual(report.read_bytes(), before)

    def test_invalid_driver_status_or_shape_is_rejected(self) -> None:
        variants: tuple[object, ...] = (
            [],
            {"status": "done"},
            {"status": "verified"},
            {"status": "verified", "presets": [None]},
            {"status": "verified", "presets": []},
            {"status": "saved_unverified", "presets": []},
            {"status": "partial", "presets": []},
            {"status": "failed", "presets": [], "pending_preset": {}},
        )
        for invalid in variants:
            process = subprocess.CompletedProcess([], 0, json.dumps(invalid))
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                qc_control.read_qc_driver_result(process, self.assets)

    def test_verified_receipt_checks_route_slot_and_exact_numeric_types(self) -> None:
        blocks = [
            {"name": b.get("cortex_control_name", b["name"]), "settings": b["settings"].copy()}
            for b in self.assets[0]["blocks"]
        ]
        preset = dict(
            name="Draft",
            slot="8B",
            verified=True,
            setlist="My Presets",
            input="In 1",
            output="Multi Out",
            blocks=blocks,
        )
        for change in ({"output": "Out 3"}, {"slot": "8C"}, {"verified": 1}):
            data = {"status": "verified", "presets": [preset | change]}
            with self.subTest(change=change), self.assertRaises(ValueError):
                qc_control.read_qc_driver_result(
                    subprocess.CompletedProcess([], 0, json.dumps(data)), self.assets, ["8B"]
                )
        self.assets[0]["blocks"][0]["settings"]["Gain"] = 1.0
        blocks[0]["settings"]["Gain"] = True
        data = {"status": "verified", "presets": [preset]}
        with self.assertRaisesRegex(ValueError, "knob value"):
            qc_control.read_qc_driver_result(
                subprocess.CompletedProcess([], 0, json.dumps(data)), self.assets, ["8B"]
            )


class PresetContracts(unittest.TestCase):
    def setUp(self) -> None:
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.source = folder / "source.bin"
        self.target = folder / "output.bin"
        self.target.write_bytes(b"previous")
        self.root = Node(
            "mantra",
            {},
            [
                Node("parameters", {"scale": b"\x052\0", "reverbSize": b"\x050\0"}, []),
                Node("customScalesParameters", {"scale": b"\x052\0"}, []),
            ],
        )
        self.source.write_bytes(self.root.encode())

    def test_scale_edits_update_both_fields_without_changing_the_request(self) -> None:
        edits = {"scale": "1"}
        build_mantra(self.source, self.target, edits)
        saved = load(self.target, "mantra")
        self.assertEqual(saved.field("parameters.scale")[1], "1")
        self.assertEqual(saved.field("customScalesParameters.scale")[1], "1")
        self.assertEqual(edits, {"scale": "1"})
        self.assertEqual(self.source.read_bytes(), self.root.encode())

    def test_conflicting_scales_never_replace_output(self) -> None:
        for key in ("parameters.scale", "customScalesParameters.scale"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Conflicting"):
                build_mantra(self.source, self.target, {"scale": "1", key: "3"})
            self.assertEqual(self.target.read_bytes(), b"previous")

    @unittest.expectedFailure
    def test_qualified_reverb_size_overrides_default_like_plain_field(self) -> None:
        build_mantra(self.source, self.target, {"parameters.reverbSize": "3"})
        self.assertEqual(load(self.target, "mantra").field("reverbSize")[1], "3")

    def test_malformed_or_wrong_family_nolly_input_keeps_previous_output(self) -> None:
        for raw in (
            b"nolly-x\0\x05",
            b"nolly-x\0\0\0extra",
            self.root.encode(),
            Node("nolly-x", {"gain": b"\x011\0"}, []).encode(),
        ):
            self.source.write_bytes(raw)
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                build_nolly(self.source, self.target, {"gain": "0.5"})
            self.assertEqual(self.target.read_bytes(), b"previous")
            self.assertEqual(self.source.read_bytes(), raw)

    def test_literal_dotted_field_takes_precedence_over_qualification(self) -> None:
        node = Node("nolly-x", {"amp.gain": b"\x051\0"}, [Node("amp", {"gain": b"\x052\0"}, [])])
        self.source.write_bytes(node.encode())
        build_nolly(self.source, self.target, {"amp.gain": "3"})
        saved = load(self.target, "nolly-x")
        self.assertEqual(saved.field("amp.gain")[1], "3")
        self.assertEqual(saved.field("gain")[1], "2")

    def test_au_interval_endpoints_and_shelf_bypass_flags(self) -> None:
        for sign, expected in ((-1, 0.0), (1, 1.0)):
            chromatic = harmony_controls(0, 9, 12 * sign)
            diatonic = harmony_controls(1, 9, 7 * sign)
            self.assertEqual(chromatic["Voice 1 L Semitones"], expected)
            self.assertEqual(chromatic["Voice 1 L Interval"], 0.5)
            self.assertEqual(diatonic["Voice 1 L Interval"], expected)
            self.assertEqual(diatonic["Voice 1 L Semitones"], 0.5)
            self.assertEqual(diatonic["Key Root Note"], 9)
        self.assertEqual(
            [k for k, v in shelf_band_settings().items() if not v], ["EQ High Shelf Active"]
        )


class EffectContracts(unittest.TestCase):
    def test_invalid_ranges_never_decode_audio(self) -> None:
        with patch("guitar_fx.read_audio") as read:
            for start, duration, bpm in ((-1, 1, 120), (0, 0.99, 120), (0, 61, 120), (0, 1, 0)):
                with (
                    self.subTest(start=start, duration=duration, bpm=bpm),
                    self.assertRaises(ValueError),
                ):
                    fx.analyze(Path("unused"), start, duration, bpm=bpm)
            read.assert_not_called()

    @unittest.expectedFailure
    def test_nonfinite_bpm_must_not_produce_a_non_json_number(self) -> None:
        wave = np.sin(np.arange(fx.SR) * 0.02).astype(np.float32)[None, :]
        with patch("guitar_fx.read_audio", return_value=wave), self.assertRaises(ValueError):
            fx.analyze(Path("synthetic"), 0, 1, bpm=float("nan"))

    @unittest.expectedFailure
    def test_zero_windowed_energy_is_rejected_or_produces_finite_measurements(self) -> None:
        impulse = np.zeros((1, fx.SR), np.float32)
        impulse[0, 0] = 0.5
        with np.errstate(invalid="ignore"):
            try:
                vector, measured = fx.features(impulse)
            except ValueError:
                return
        self.assertTrue(np.isfinite(vector).all())
        json.dumps(measured, allow_nan=False)

    def test_numeric_model_outputs_clip_at_both_ends_and_respect_octave(self) -> None:
        model = {
            "version": fx.VERSION,
            "mean": [0.0],
            "scale": [1.0],
            "features": [],
            "heads": {"pitch": {"method": "constant", "value": "down"}},
            "numeric": {
                "delay_mix": {"method": "constant", "value": 2, "min": 0, "max": 1},
                "delay_feedback": {"method": "ridge", "weights": [-1, 0], "min": 0, "max": 1},
                "pitch_semitones": {"method": "octave_class", "min": -12, "max": 12},
            },
        }
        result, _ = fx.predict([0.0], model)
        self.assertEqual((result["delay_mix"], result["delay_feedback"]), (1.0, 0.0))
        self.assertEqual(result["pitch_semitones"], -12)

    def test_plugin_only_effects_cannot_be_listed_as_native_candidates(self) -> None:
        wave = np.sin(np.arange(fx.SR) * 0.02).astype(np.float32)[None, :]
        _, measured = fx.features(wave)
        prediction = dict(fx.rules(measured), delay="on")
        catalog = [
            dict(name="Digital Delay", kind="plugin", required_plugin="Example"),
            dict(name="Low-High Cut", kind="device", required_plugin=None),
        ]
        with patch("quad_cortex.qc_catalog.load_catalog", return_value=catalog):
            chain = fx.candidate(prediction, measured)
        extras = chain["additional_effect_candidates"]
        self.assertEqual([block["name"] for block in extras], ["Low-High Cut"])

    def test_prediction_requires_measurements_and_projection_for_each_head_type(self) -> None:
        for key in ("heads", "numeric"):
            for method in ("rules", "rbf_ridge"):
                model: dict[str, Any] = dict(
                    version=fx.VERSION, mean=[0.0], scale=[1.0], features=[], heads={}, numeric={}
                )
                model[key]["delay"] = {"method": method}
                with self.subTest(key=key, method=method), self.assertRaises(ValueError):
                    fx.predict([0.0], model)
