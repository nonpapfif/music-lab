import base64
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

from stem_analysis import inspect_timeline

# One second of generated silence, encoded as stereo FLAC at 44100 Hz.
SILENT_FLAC = base64.b64decode(
    "ZkxhQwAAACISABIAAAAOAAAQCsRC8AAArETSsSAZkBm2OdWn4rNGPpyXhAAALAwAAABMYXZmNjMuMS4xMD"
    "IBAAAAFAAAAGVuY29kZXI9TGF2ZjYzLjEuMTAy//hZGABrAAAAAAAAEIr/+FkYAWwAAAAAAACH///4WRgC"
    "ZQAAAAAAAL5l//hZGANiAAAAAAAAKRD/+FkYBHcAAAAAAADNUf/4WRgFcAAAAAAAAFok//hZGAZ5AAAAAA"
    "AAY77/+FkYB34AAAAAAAD0y//4WRgIUwAAAAAAACs5//h5GAkKQ3AAAAAAAACYhQ=="
)


class InspectTimelineTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.bundle = Path(folder).resolve() / "bundle"
        self.bundle.mkdir()
        self.audio = self.bundle / "audio.flac"
        self.audio.write_bytes(SILENT_FLAC)
        self.manifest = self.bundle / "manifest.json"
        self.document: dict[str, Any] = {
            "schema_version": 1,
            "recording_id": "a" * 64,
            "title": "Reference",
            "source": {
                "kind": "prepared",
                "version": "Album recording",
                "url": None,
                "source_id": None,
                "identity_basis": "original-sha256",
                "trim_offset_seconds": 0.5,
                "trim_end_seconds": 1.5,
                "original_duration_seconds": None,
                "boundary_verified": True,
                "gain_db": -4,
            },
            "audio": {
                "path": "audio.flac",
                "sha256": hashlib.sha256(self.audio.read_bytes()).hexdigest(),
                "duration_seconds": 1.0,
                "frames": 44100,
                "sample_rate": 44100,
                "channels": 2,
            },
            "timeline": {
                "coordinate_system": "prepared-audio-seconds",
                "tempo": 120,
                "beats_per_bar": 4,
                "steps_per_beat": 2,
                "first_downbeat": {"seconds": 0.0, "method": "user"},
                "bars": [
                    {
                        "bar": 1,
                        "kind": "measure",
                        "start": 0.0,
                        "end": 1.0,
                        "beats": [0.0, 0.5],
                        "cell_starts": [0.0, 0.25, 0.5, 0.75],
                    }
                ],
                "sections": [
                    {
                        "name": "Refrain",
                        "start_bar": 1,
                        "end_bar": 1,
                        "start": 0.0,
                        "end": 1.0,
                        "evidence": {"note": "Caf\u00e9 recording"},
                    }
                ],
            },
        }
        self.write_manifest()

    def write_manifest(self, *, revise: bool = True) -> None:
        if revise:
            data = json.dumps(
                self.document["timeline"],
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
            self.document["timeline_revision"] = hashlib.sha256(data).hexdigest()
        self.manifest.write_text(json.dumps(self.document, indent=2), encoding="utf-8")

    def test_cli_reports_validated_bundle_without_writing(self) -> None:
        manifest_bytes = self.manifest.read_bytes()
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "stem_analysis", "inspect-timeline", str(self.manifest)],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(json.loads(proc.stdout), {**self.document, "audio_path": str(self.audio)})
        self.assertEqual(self.manifest.read_bytes(), manifest_bytes)

    def test_hash_mismatches_fail(self) -> None:
        self.audio.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, r"audio\.sha256 does not match"):
            inspect_timeline(self.manifest)
        self.document["timeline"]["tempo"] = 121
        self.write_manifest(revise=False)
        with self.assertRaisesRegex(ValueError, "timeline_revision does not match"):
            inspect_timeline(self.manifest)

    def test_corrupt_or_non_flac_audio_fails_even_with_a_matching_hash(self) -> None:
        wrong_block_type = SILENT_FLAC[:4] + b"\x01" + SILENT_FLAC[5:]
        for payload in (b"not audio" * 6, SILENT_FLAC[:41], wrong_block_type):
            with self.subTest(size=len(payload)):
                self.audio.write_bytes(payload)
                self.document["audio"]["sha256"] = hashlib.sha256(payload).hexdigest()
                self.write_manifest()
                with self.assertRaisesRegex(ValueError, "native FLAC STREAMINFO"):
                    inspect_timeline(self.manifest)

    def test_flac_metadata_must_match_the_manifest(self) -> None:
        self.document["audio"]["frames"] += 1
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "FLAC sample rate, channels or frame count"):
            inspect_timeline(self.manifest)

    def test_prepared_identity_matches_audio_and_preserves_imported_gain(self) -> None:
        self.document["source"].update(identity_basis="prepared-sha256", gain_db=-3.0)
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "recording_id must match audio"):
            inspect_timeline(self.manifest)
        self.document["recording_id"] = self.document["audio"]["sha256"]
        self.write_manifest()
        self.assertEqual(inspect_timeline(self.manifest)["source"]["gain_db"], -3.0)

    def test_audio_path_must_stay_inside_the_bundle(self) -> None:
        outside = self.bundle.parent / "outside.flac"
        outside.write_bytes(self.audio.read_bytes())
        (self.bundle / "alias.flac").symlink_to(outside)
        for path in (str(outside), "../outside.flac", "alias.flac", "nested//audio.flac"):
            with self.subTest(path=path):
                self.document["audio"]["path"] = path
                self.write_manifest()
                with self.assertRaisesRegex(ValueError, "inside the bundle"):
                    inspect_timeline(self.manifest)

    def test_invalid_coordinates_fail_even_with_matching_hash(self) -> None:
        self.document["timeline"]["bars"][0]["cell_starts"].append(1.25)
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "ordered times within the bar"):
            inspect_timeline(self.manifest)

    def test_key_sections_are_optional_but_must_cover_the_grid(self) -> None:
        timeline = self.document["timeline"]
        timeline["key_sections"] = [{"start_bar": 1, "end_bar": 1}]
        self.write_manifest()
        inspect_timeline(self.manifest)
        timeline["key_sections"] = [{"start_bar": 2, "end_bar": 2}]
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "key_sections"):
            inspect_timeline(self.manifest)

    def test_bars_must_cover_all_audio_even_with_a_matching_hash(self) -> None:
        timeline = self.document["timeline"]
        timeline["sections"] = []
        bar = timeline["bars"][0]
        bar["start"] = 0.25
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "must start at 0.0 seconds"):
            inspect_timeline(self.manifest)
        bar.update(start=0.0, end=0.9)
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "bars must end at the prepared audio duration"):
            inspect_timeline(self.manifest)
        bar.update(end=0.5, beats=[0.0], cell_starts=[0.0, 0.25])
        timeline["bars"].append(
            {"bar": 2, "start": 0.75, "end": 1.0, "beats": [0.75], "cell_starts": [0.75]}
        )
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "must start at 0.5 seconds"):
            inspect_timeline(self.manifest)

    def test_bar_grids_must_be_nonempty_even_with_a_matching_hash(self) -> None:
        bar = self.document["timeline"]["bars"][0]
        for field in ("beats", "cell_starts"):
            with self.subTest(field=field):
                original = bar[field]
                bar[field] = []
                self.write_manifest()
                with self.assertRaisesRegex(ValueError, rf"{field} must be a nonempty array"):
                    inspect_timeline(self.manifest)
                bar[field] = original

    def test_invalid_schema_and_trim_fail(self) -> None:
        self.document["source"]["trim_end_seconds"] = 1.75
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "source trim bounds"):
            inspect_timeline(self.manifest)
        self.document["schema_version"] = True
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "Unsupported manifest schema_version"):
            inspect_timeline(self.manifest)

    def assert_rejected_fields(
        self, cases: list[tuple[dict[str, Any], dict[str, Any], str]]
    ) -> None:
        for target, patch, reason in cases:
            with self.subTest(patch=patch):
                previous = target.copy()
                try:
                    target.update(patch)
                    self.write_manifest()
                    with self.assertRaisesRegex(ValueError, reason):
                        inspect_timeline(self.manifest)
                finally:
                    target.clear()
                    target.update(previous)

    def test_identity_source_and_stream_must_agree_before_inspection(self) -> None:
        cases: list[tuple[dict[str, Any], dict[str, Any], str]] = [
            (self.document, {"title": " "}, "title"),
            (self.document, {"recording_id": "missing"}, "recording_id"),
            (self.document["audio"], {"sample_rate": 48000}, "44100"),
            (self.document["audio"], {"channels": 1}, "two channels"),
            (self.document["audio"], {"frames": 0}, "positive"),
            (self.document["audio"], {"duration_seconds": 1.1}, "does not match"),
            (self.document["source"], {"kind": "unknown"}, "source.kind"),
            (self.document["source"], {"version": 3}, "source.version"),
            (self.document["source"], {"identity_basis": "url"}, "identity_basis"),
            (self.document["source"], {"boundary_verified": 1}, "boundary_verified"),
            (self.document["source"], {"kind": "local", "gain_db": -3}, "gain_db"),
            (self.document["source"], {"original_duration_seconds": 1.4}, "exceeds"),
            (self.document["source"], {"trim_offset_seconds": False}, "finite number"),
        ]
        self.assert_rejected_fields(cases)

    def test_revised_timeline_rejects_impossible_bar_and_section_coordinates(self) -> None:
        clock = self.document["timeline"]
        bar = clock["bars"][0]
        section = clock["sections"][0]
        cases: list[tuple[dict[str, Any], dict[str, Any], str]] = [
            (clock, {"coordinate_system": "original-seconds"}, "coordinate_system"),
            (clock, {"tempo": 301}, "tempo"),
            (clock, {"beats_per_bar": 0}, "beats_per_bar"),
            (clock, {"steps_per_beat": 3}, "steps_per_beat"),
            (clock, {"first_downbeat": {"seconds": 1.0}}, "first_downbeat"),
            (clock, {"bars": []}, "nonempty array"),
            (bar, {"bar": 0}, "must be 1"),
            (bar, {"end": 0}, "nonempty interval"),
            (bar, {"beat_clock": "automatic"}, "declared"),
            (bar, {"beats_per_bar": 1}, "beats exceeds"),
            (bar, {"beats_per_bar": 2, "cell_starts": [0, 0.1, 0.2, 0.3, 0.4]}, "cell_starts"),
            (section, {"end_bar": 2}, "valid start_bar"),
            (section, {"end": 0.75}, "times must match"),
            (clock, {"key_sections": []}, "key_sections"),
        ]
        self.assert_rejected_fields(cases)

    def test_key_windows_can_differ_from_sections_but_cannot_drop_the_last_bar(self) -> None:
        timeline = self.document["timeline"]
        timeline["bars"] = [
            {"bar": 1, "start": 0, "end": 0.5, "beats": [0], "cell_starts": [0, 0.25]},
            {"bar": 2, "start": 0.5, "end": 1, "beats": [0.5], "cell_starts": [0.5, 0.75]},
        ]
        timeline["sections"][0]["end_bar"] = 2
        timeline["key_sections"] = [{"start_bar": 1, "end_bar": 1}]
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "cover all bars"):
            inspect_timeline(self.manifest)
        timeline["key_sections"].append({"start_bar": 2, "end_bar": 2})
        self.write_manifest()
        checked = inspect_timeline(self.manifest)["timeline"]
        self.assertEqual(len(checked["sections"]), 1)
        self.assertEqual(len(checked["key_sections"]), 2)

    def test_inspector_reports_bad_structure_and_duplicate_fields_without_rewriting(self) -> None:
        self.document["timeline"]["sections"] = {}
        self.write_manifest()
        with self.assertRaisesRegex(TypeError, "sections must be an array"):
            inspect_timeline(self.manifest)
        self.manifest.write_text('{"schema_version": 1, "schema_version": 2}')
        original = self.manifest.read_bytes()
        result = subprocess.run(
            [sys.executable, "-m", "stem_analysis", "inspect-timeline", str(self.manifest)],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(result.stdout)
        self.assertIn("Duplicate manifest field", result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertEqual(self.manifest.read_bytes(), original)

    def test_layer_inventory_retains_user_labels_review_and_original_evidence(self) -> None:
        path = self.bundle / "instrument-map.json"
        item = {
            "review": "manual",
            "layers": [
                {"layer_id": "guitar", "presence": "heard", "label": "기타"},
                {"layer_id": "keys", "presence": "unresolved"},
                {"layer_id": "bass", "presence": "heard"},
            ],
        }
        path.write_text(json.dumps(item, ensure_ascii=False))
        original = path.read_bytes()
        result = subprocess.run(
            [sys.executable, "-m", "stem_analysis", "inspect-layer-map", str(path)],
            capture_output=True,
            text=True,
            check=True,
        )
        inventory = json.loads(result.stdout)
        self.assertEqual(inventory["instrument_map"], item)
        self.assertEqual(inventory["presence_counts"], {"heard": 2, "unresolved": 1})
        self.assertEqual(path.read_bytes(), original)

    def test_ambiguous_layer_inventories_are_not_counted(self) -> None:
        from stem_analysis import inspect_layer_map

        path = self.bundle / "instrument-map.json"
        voice = {"layer_id": "voice", "presence": "heard"}
        for layers, reason in [
            ([], "at least one"),
            ([voice, voice], "distinct"),
            ([{"layer_id": "voice"}], "presence"),
            ([None], "object"),
        ]:
            with self.subTest(layers=layers):
                path.write_text(json.dumps({"layers": layers}))
                with self.assertRaisesRegex((TypeError, ValueError), reason):
                    inspect_layer_map(path)
