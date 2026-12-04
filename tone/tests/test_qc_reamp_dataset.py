"""Offline lookup checks; test fixtures are synthetic, not QC ground truth."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from pedalboard.io import AudioFile

from quad_cortex.reamp_dataset import Block, ReampDataset, sha256
from research.qc_reamp_prepare import plan


class ReampDatasetTest(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifest = self.root / "manifest.json"
        self.audio = np.linspace(-.01, .01, 100, dtype=np.float32)[None, :]
        for name in ("di.wav", "render.wav"):
            with AudioFile(str(self.root / name), "w", 48000, 1) as stream:
                stream.write(self.audio)
        self.asset: dict[str, Any] = dict(path="di.wav", sha256=sha256(self.root / "di.wav"),
                          frames=100, sample_rate=48000, channels=1)
        self.block = dict(name="Brit 2203", parameters={"Gain": "4.5", "Output": "0.0 dB"})
        self.row: dict[str, Any] = dict(id="r", kind="verified_reamp", input_id="p1",
                        audio=dict(self.asset, path="render.wav",
                                   sha256=sha256(self.root / "render.wav")),
                        blocks=[self.block], slot="8A",
                        capture=dict(readback_verified=True, firmware="4.1.0",
                                     cortex_control_version="4.1.0", master=50,
                                     route="In 1 -> Out 3", readback_receipt="receipt.json",
                                     latency_frames=123))

        receipt = self.root / "receipt.json"
        receipt.write_text(json.dumps(dict(slot="8A", blocks=[self.block],
                                          firmware="4.1.0", cortex_control_version="4.1.0",
                                          master=50, route="In 1 -> Out 3")))
        self.row["capture"]["readback_receipt_sha256"] = sha256(receipt)

    def dataset(self) -> ReampDataset:
        self.manifest.write_text(json.dumps(dict(schema_version=1, inputs={"p1": self.asset},
                                                 renders=[self.row])))
        return ReampDataset(self.manifest)

    def test_planned_catalog_grid(self) -> None:
        frozen = plan()
        self.assertEqual(len(frozen["stock"]), 20)
        self.assertEqual(len(frozen["ported_amps"]), 15)
        self.assertEqual(len(frozen["grid"]), 5)
        cells = sum(len(entry["cabs"]) for entry in frozen["stock"]) * 5 * 2
        self.assertEqual(cells, 380)
        self.assertEqual(frozen["status"], "planned_not_measured")

    def test_exact_capture(self) -> None:
        dataset = self.dataset()
        block = Block.parse(self.block)
        result = dataset.lookup("p1", self.asset["sha256"], (block,))
        self.assertEqual(result.id, "r")
        self.assertEqual(dataset.candidates("p1", "Brit 2203"), [result])
        self.assertEqual(dataset.candidates("p1", "Brit 2203", "Cab"), [])
        with AudioFile(str(self.root / "render.wav")) as stream:
            np.testing.assert_array_equal(dataset.read("r"), stream.read(100))
        with self.assertRaises(KeyError):
            dataset.lookup("p1", "not-the-same-di", (block,))
        with self.assertRaises(KeyError):
            dataset.lookup("p1", self.asset["sha256"],
                           (Block("Brit 2203", (("Gain", "4.6"),)),))

    def test_capture_metadata_safety(self) -> None:
        self.row["slot"] = "7H"
        with self.assertRaises(ValueError):
            self.dataset()
        self.row["slot"] = "8A"
        self.row["capture"]["readback_verified"] = False
        with self.assertRaises(ValueError):
            self.dataset()

    def test_receipt_mismatch(self) -> None:
        self.row["blocks"][0]["parameters"]["Gain"] = "5.0"
        with self.assertRaisesRegex(ValueError, "Readback receipt does not match"):
            self.dataset()

    def test_historical_opt_in(self) -> None:
        self.row.update(kind="historical_scene", slot="7C", blocks=[],
                        capture={"readback_verified": False})
        dataset = self.dataset()
        self.assertEqual(dataset.candidates("p1", "Brit 2203"), [])
        with self.assertRaises(ValueError):
            dataset.read("r")
        self.assertEqual(dataset.read("r", allow_historical=True).shape, (1, 100))

    def test_hash_and_path_verification(self) -> None:
        dataset = self.dataset()
        (self.root / "render.wav").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            dataset.read("r")
        self.asset["path"] = "../other.wav"
        with self.assertRaisesRegex(ValueError, "leaves dataset root"):
            self.dataset()

    def test_metadata_mismatch(self) -> None:
        self.row["audio"]["frames"] = 101
        with self.assertRaisesRegex(ValueError, "metadata mismatch"):
            self.dataset().read("r")

    def test_digital_route_requires_raw_stereo_provenance(self) -> None:
        route = "USB 5 -> USB 3/4"
        raw = self.root / "stereo.wav"
        with AudioFile(str(self.root / "render.wav")) as stream:
            samples = stream.read(100)
        with AudioFile(str(raw), "w", 48000, 2, bit_depth=32) as stream:
            stream.write(np.repeat(samples, 2, axis=0))
        metadata = dict(route=route, raw_stereo=raw.name, raw_stereo_sha256=sha256(raw),
                        crop_start_frame=0, channel_reduction="identical_left")
        self.row["capture"].update(metadata)
        receipt = self.root / "receipt.json"
        observed = json.loads(receipt.read_text())
        observed.update(metadata, latency_frames=123)
        receipt.write_text(json.dumps(observed))
        self.row["capture"]["readback_receipt_sha256"] = sha256(receipt)
        with self.assertRaisesRegex(ValueError, "Unexpected QC measurement route"):
            self.dataset()
        self.manifest.write_text(json.dumps(dict(
            schema_version=1, measurement_route=route,
            inputs={"p1": self.asset}, renders=[self.row],
        )))
        np.testing.assert_array_equal(ReampDataset(self.manifest).read("r"), samples)
        manifest = json.loads(self.manifest.read_text())
        manifest["timing_calibration"] = {"status": "baseline_calibrated_end_repeat_shifted"}
        self.manifest.write_text(json.dumps(manifest))
        self.assertEqual(ReampDataset(self.manifest).timing_calibration,
                         manifest["timing_calibration"])
        manifest["renders"][0]["capture"]["catalog_plugin"] = "Archetype: Tim Henson X"
        self.manifest.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "Catalog plugin identity mismatch"):
            ReampDataset(self.manifest)
        manifest["renders"][0]["capture"].pop("catalog_plugin")
        self.manifest.write_text(json.dumps(manifest))
        raw.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Raw stereo capture hash mismatch"):
            ReampDataset(self.manifest).read("r")


if __name__ == "__main__":
    unittest.main()
