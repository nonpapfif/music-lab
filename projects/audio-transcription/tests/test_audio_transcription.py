import base64
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

from audio_transcription import inspect_stems

# One second of generated silence, encoded as stereo FLAC at 44100 Hz.
SILENT_FLAC = base64.b64decode(
    "ZkxhQwAAACISABIAAAAOAAAQCsRC8AAArETSsSAZkBm2OdWn4rNGPpyXhAAALAwAAABMYXZmNjMuMS4xMD"
    "IBAAAAFAAAAGVuY29kZXI9TGF2ZjYzLjEuMTAy//hZGABrAAAAAAAAEIr/+FkYAWwAAAAAAACH///4WRgC"
    "ZQAAAAAAAL5l//hZGANiAAAAAAAAKRD/+FkYBHcAAAAAAADNUf/4WRgFcAAAAAAAAFok//hZGAZ5AAAAAA"
    "AAY77/+FkYB34AAAAAAAD0y//4WRgIUwAAAAAAACs5//h5GAkKQ3AAAAAAAACYhQ=="
)


class InspectStemsTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(temp).resolve()
        self.bundle = self.root / "separated"
        self.stem = self.bundle / "stems/guitar.flac"
        self.stem.parent.mkdir(parents=True)
        self.stem.write_bytes(SILENT_FLAC)
        self.layer_map = self.bundle / "instrument-map.json"

        self.clock = {"sample_rate": 44100, "channels": 2, "frames": 44100}
        timeline = {"coordinate_system": "prepared-audio-seconds", "sections": []}
        canonical = json.dumps(
            timeline, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
        self.audio_digest = hashlib.sha256(SILENT_FLAC).hexdigest()
        self.recording = self.root / "recording/manifest.json"
        self.reference = self.recording.parent / "audio.flac"
        self.reference.parent.mkdir()
        self.reference.write_bytes(SILENT_FLAC)
        self.record: dict[str, Any] = {
            "schema_version": 1,
            "recording_id": "a" * 64,
            "timeline_revision": hashlib.sha256(canonical).hexdigest(),
            "timeline": timeline,
            "audio": {**self.clock, "path": "audio.flac", "sha256": self.audio_digest},
        }
        self.recording.write_text(json.dumps(self.record))

        self.manifest = self.bundle / "manifest.json"
        self.document: dict[str, Any] = {
            **self.clock,
            "schema_version": 1,
            "recording_id": self.record["recording_id"],
            "timeline_revision": self.record["timeline_revision"],
            "source_audio_sha256": self.audio_digest,
            "stems": {"guitar": {"path": "stems/guitar.flac", "sha256": self.audio_digest}},
            "model": {"id": "separation-example", "listening_verified": False},
            "layer_map": {"path": "instrument-map.json"},
        }
        self.layer_data: dict[str, Any] = {
            "recording_id": self.document["recording_id"],
            "timeline_revision": self.document["timeline_revision"],
            "source_audio_sha256": self.document["source_audio_sha256"],
            "coordinate_system": "prepared-audio-seconds",
            "review": "not_reviewed",
            "layers": [{"layer_id": "guitar", "presence": "probable"}],
        }
        self.write_layer_map(self.layer_data)

    def write_stem_manifest(self) -> None:
        self.manifest.write_text(json.dumps(self.document), encoding="utf-8")

    def write_layer_map(self, data: dict[str, Any]) -> None:
        content = json.dumps(data).encode("utf-8")
        self.layer_map.write_bytes(content)
        self.document["layer_map"]["sha256"] = hashlib.sha256(content).hexdigest()
        self.write_stem_manifest()

    def test_cli_preserves_metadata_and_resolves_stems(self) -> None:
        files = [self.manifest, self.stem, self.layer_map, self.recording, self.reference]
        before = [path.read_bytes() for path in files]
        command = [sys.executable, "-B", "-m", "audio_transcription", "inspect-stems"]
        proc = subprocess.run(
            [*command, str(self.manifest), "--recording", str(self.recording)],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(
            json.loads(proc.stdout), {**self.document, "stem_paths": {"guitar": str(self.stem)}}
        )
        self.assertEqual([path.read_bytes() for path in files], before)

    def test_stem_hash_and_clock_are_verified(self) -> None:
        stem = self.document["stems"]["guitar"]
        stem["sha256"] = "0" * 64
        self.write_stem_manifest()
        with self.assertRaisesRegex(ValueError, r"stems.guitar.sha256 does not match"):
            inspect_stems(self.manifest)
        stem["sha256"] = self.audio_digest
        self.document["frames"] += 1
        self.write_stem_manifest()
        with self.assertRaisesRegex(
            ValueError, r"stems.guitar sample rate, channels or frame count"
        ):
            inspect_stems(self.manifest)

    def test_non_flac_stem_is_rejected_even_with_a_matching_hash(self) -> None:
        not_flac = b"plain text masquerading as FLAC" * 3
        self.stem.write_bytes(not_flac)
        self.document["stems"]["guitar"]["sha256"] = hashlib.sha256(not_flac).hexdigest()
        self.write_stem_manifest()
        with self.assertRaisesRegex(ValueError, "native FLAC STREAMINFO"):
            inspect_stems(self.manifest)

    def test_artifact_paths_cannot_escape_the_bundle(self) -> None:
        outside = self.root / "outside.flac"
        outside.write_bytes(SILENT_FLAC)
        (self.bundle / "alias.flac").symlink_to(outside)
        for path in (str(outside), "../outside.flac", "alias.flac"):
            with self.subTest(path=path):
                self.document["stems"]["guitar"]["path"] = path
                self.write_stem_manifest()
                with self.assertRaisesRegex(ValueError, "inside the bundle"):
                    inspect_stems(self.manifest)

    def test_layer_map_requires_matching_valid_json(self) -> None:
        self.layer_map.write_bytes(b"{")
        with self.assertRaisesRegex(ValueError, r"layer_map.sha256 does not match"):
            inspect_stems(self.manifest)
        self.document["layer_map"]["sha256"] = hashlib.sha256(b"{").hexdigest()
        self.write_stem_manifest()
        with self.assertRaisesRegex(ValueError, "Layer map:"):
            inspect_stems(self.manifest)

    def test_layer_map_identity_must_match_even_with_a_valid_hash(self) -> None:
        for key, changed in (
            ("recording_id", "0" * 64),
            ("timeline_revision", "0" * 64),
            ("source_audio_sha256", "0" * 64),
            ("coordinate_system", "original-audio-seconds"),
        ):
            with self.subTest(key=key):
                self.write_layer_map({**self.layer_data, key: changed})
                with self.assertRaisesRegex(ValueError, rf"layer_map\.{key}"):
                    inspect_stems(self.manifest)

    def test_layer_map_requires_identity_clock_and_layers(self) -> None:
        for key in (
            "recording_id",
            "timeline_revision",
            "source_audio_sha256",
            "coordinate_system",
            "layers",
        ):
            with self.subTest(key=key):
                data = self.layer_data.copy()
                del data[key]
                self.write_layer_map(data)
                with self.assertRaisesRegex((ValueError, TypeError), rf"layer_map\.{key}"):
                    inspect_stems(self.manifest)

    def test_layer_map_requires_unique_ids_and_all_stems(self) -> None:
        guitar = self.layer_data["layers"][0]
        for layers, message in (
            ([{"layer_id": "piano"}], "missing stem layers: guitar"),
            ([guitar, guitar], "Duplicate layer_map layer_id"),
            ([guitar, {"layer_id": " "}], "layer_id must be nonempty text"),
        ):
            with self.subTest(message=message):
                self.write_layer_map({**self.layer_data, "layers": layers})
                with self.assertRaisesRegex(ValueError, message):
                    inspect_stems(self.manifest)

    def test_layer_map_can_include_additional_unresolved_layers(self) -> None:
        extra = {"layer_id": "keys", "presence": "unresolved", "evidence": {"source": "mix"}}
        data = {**self.layer_data, "layers": [*self.layer_data["layers"], extra]}
        self.write_layer_map(data)
        self.assertEqual(inspect_stems(self.manifest)["stem_paths"], {"guitar": str(self.stem)})
        self.assertEqual(json.loads(self.layer_map.read_bytes()), data)

    def test_recording_manifest_cannot_be_rebound_to_different_content(self) -> None:
        self.record["timeline"]["sections"] = [{"name": "Later edit"}]
        self.recording.write_text(json.dumps(self.record))
        with self.assertRaisesRegex(ValueError, "Recording timeline does not match"):
            inspect_stems(self.manifest, self.recording)
        self.record["timeline"]["sections"] = []
        self.recording.write_text(json.dumps(self.record))
        self.reference.write_bytes(SILENT_FLAC + b"changed")
        with self.assertRaisesRegex(ValueError, r"Recording audio.sha256 does not match"):
            inspect_stems(self.manifest, self.recording)
