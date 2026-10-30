from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent / "scripts"))
import mvsep_batch
from separation_orchestrator import (
    export_local,
    local_first_jobs,
    prepare_api_fallback,
    run,
)


class SeparationRoutingTests(unittest.TestCase):
    def test_environment_token_takes_priority(self) -> None:
        with (
            patch.dict(mvsep_batch.os.environ, {"MVSEP_API_TOKEN": "test-env-token"}),
            patch.object(mvsep_batch, "KEY_FILE", Path("/nonexistent/token")),
        ):
            self.assertEqual(mvsep_batch.read_token(), "test-env-token")

    def test_key_file_works_without_environment_token(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "token"
            path.write_text("test-file-token\n")
            with (
                patch.dict(mvsep_batch.os.environ, {"MVSEP_API_TOKEN": ""}),
                patch.object(mvsep_batch, "KEY_FILE", path),
            ):
                self.assertEqual(mvsep_batch.read_token(), "test-file-token")

    def test_missing_token_reports_configuration_error(self) -> None:
        with (
            patch.dict(mvsep_batch.os.environ, {"MVSEP_API_TOKEN": ""}),
            patch.object(mvsep_batch, "KEY_FILE", None),
            self.assertRaisesRegex(RuntimeError, "Set MVSEP_API_TOKEN"),
        ):
            mvsep_batch.read_token()

    def test_environment_launch_does_not_put_token_in_command(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            state = base / "state.json"
            state.write_text(json.dumps({"status": "prepared"}))
            with (
                patch.dict(
                    mvsep_batch.os.environ, {"MVSEP_API_TOKEN": "test-env-token"}
                ),
                patch.object(mvsep_batch, "BASE", base),
                patch.object(mvsep_batch, "STATE", state),
                patch.object(mvsep_batch, "KEY_FILE", None),
                patch.object(mvsep_batch.shutil, "which", return_value=None),
                patch.object(mvsep_batch.subprocess, "Popen") as process,
                patch.object(mvsep_batch, "log"),
            ):
                process.return_value.pid = 12345
                mvsep_batch.launch()
            command = process.call_args.args[0]
            self.assertNotIn("--key-file", command)
            self.assertNotIn("test-env-token", command)

    def make_plan(self, base: Path) -> dict:
        source = base / "input.flac"
        sf.write(source, np.full((10000, 2), 0.25), 44100, subtype="PCM_24")
        mapping = base / "instrument-map.json"
        mapping.write_text(
            json.dumps(
                {
                    "revision": 1,
                    "source_id": "test-source",
                    "layers": [
                        {
                            "layer_id": "guitar-layer",
                            "family": "guitar",
                            "presence": "confirmed",
                        },
                        {
                            "layer_id": "drums-layer",
                            "family": "drums",
                            "presence": "confirmed",
                        },
                    ],
                }
            )
        )
        settings = {"sep_type": 31, "output_format": 2, "is_demo": 0}
        api_plan = base / "fallback.json"
        api_plan.write_text(
            json.dumps(
                {
                    "tracks": {"test": {"path": str(source)}},
                    "jobs": [
                        {"song": "test", "stem": stem, "settings": settings}
                        for stem in ["guitar", "drums"]
                    ],
                }
            )
        )
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        return {
            "execution_order": "local_first",
            "work_dir": str(base),
            "api_fallback_plan": str(api_plan),
            "api_plan": str(base / "api-plan.json"),
            "api_work_dir": str(base / "api"),
            "reused_outputs": [],
            "tracks": {
                "test": {
                    "path": str(source),
                    "sha256": digest,
                    "source_id": "test-source",
                    "instrument_map": str(mapping),
                    "instrument_map_revision": 1,
                    "targets": [
                        {"stem": stem, "target_layer_ids": [stem + "-layer"]}
                        for stem in ["guitar", "drums"]
                    ],
                }
            },
            "local_jobs": [
                {
                    "id": "test-model",
                    "song": "test",
                    "model_id": "model",
                    "input": str(source),
                    "input_sha256": digest,
                    "targets": ["guitar", "drums"],
                    "output": str(base / "local"),
                }
            ],
        }

    def test_unconfirmed_instrument_is_blocked_before_separation(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            plan = self.make_plan(Path(folder))
            path = Path(plan["tracks"]["test"]["instrument_map"])
            data = json.loads(path.read_text())
            data["layers"][0]["presence"] = "absent"
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(RuntimeError, "presence is unconfirmed"):
                local_first_jobs(plan)

    def test_only_failed_targets_go_to_api(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            plan = self.make_plan(Path(folder))
            state = {
                "reused_outputs": [],
                "jobs": {
                    "test-model": {
                        "status": "complete",
                        "outputs": [
                            {"stem": "guitar", "listening_review": "not_reviewed"}
                        ],
                    }
                },
            }
            self.assertTrue(prepare_api_fallback(plan, state))
            jobs = json.loads(Path(plan["api_plan"]).read_text())["jobs"]
            self.assertEqual([job["stem"] for job in jobs], ["drums"])

    def test_unreviewed_local_output_does_not_trigger_api(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            plan = self.make_plan(Path(folder))
            state = {
                "reused_outputs": [],
                "jobs": {
                    "test-model": {
                        "status": "complete",
                        "outputs": [
                            {"stem": stem, "listening_review": "not_reviewed"}
                            for stem in ["guitar", "drums"]
                        ],
                    }
                },
            }
            self.assertFalse(prepare_api_fallback(plan, state))
            self.assertFalse(Path(plan["api_plan"]).exists())

    def test_valid_existing_outputs_do_not_start_workers(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            plan = self.make_plan(Path(folder))
            track = plan["tracks"]["test"]
            for stem in ["guitar", "drums"]:
                plan["reused_outputs"].append(
                    {
                        "song": "test",
                        "stem": stem,
                        "input_sha256": track["sha256"],
                        "flac": track["path"],
                        "mp3": track["path"],
                        "flac_sha256": track["sha256"],
                        "mp3_sha256": track["sha256"],
                    }
                )
            with (
                patch("separation_orchestrator.ensure_api") as api,
                patch("separation_orchestrator.subprocess.run") as worker,
            ):
                run(plan, {})
            api.assert_not_called()
            worker.assert_not_called()
            state = json.loads((Path(folder) / "workflow.json").read_text())
            self.assertEqual(state["api_status"], "not_needed")
            self.assertEqual(state["listening_review"], "not_reviewed")

    def test_unrequested_outputs_are_not_exported(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            plan = self.make_plan(base)
            output = base / "local"
            output.mkdir()
            for stem in ["guitar", "piano"]:
                sf.write(
                    output / (stem + ".wav"),
                    np.full((10000, 2), 0.25),
                    44100,
                    subtype="FLOAT",
                )
            job = {**plan["local_jobs"][0], "selected_outputs": ["guitar"]}
            records = export_local(plan, job, {"id": "model"})
            self.assertEqual([item["stem"] for item in records], ["guitar"])
            self.assertEqual(list(output.glob("*.wav")), [])
            self.assertFalse((output / "piano.flac").exists())
            self.assertFalse((output / "piano.mp3").exists())

    def test_silent_selected_output_is_not_delivered(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            plan = self.make_plan(base)
            output = base / "local"
            output.mkdir()
            sf.write(
                output / "guitar.wav", np.zeros((10000, 2)), 44100, subtype="FLOAT"
            )
            job = {**plan["local_jobs"][0], "selected_outputs": ["guitar"]}
            with self.assertRaisesRegex(RuntimeError, "silent"):
                export_local(plan, job, {"id": "model"})
            self.assertFalse((output / "guitar.flac").exists())
            self.assertFalse((output / "guitar.wav").exists())

    def test_api_selected_outputs_excludes_unrequested_audio(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            song = base / "test"
            song.mkdir()
            selected = ["lead-guitar", "rhythm-guitar"]
            for stem in selected:
                sf.write(song / f"{stem}.flac", np.full((10000, 2), 0.25),
                         44100, subtype="PCM_16")
            state = {"download_residuals": False, "tracks": {"test": {"frames": 10000}}}
            result = {"data": {"files": [
                {"type": stem, "url": "https://example.invalid/unused"}
                for stem in [*selected, "all-guitar", "no-guitar"]
            ]}}
            job = {"song": "test", "stem": "lead-guitar", "selected_outputs": selected}
            with (
                patch.object(mvsep_batch, "BASE", base),
                patch.object(mvsep_batch, "save"),
                patch.object(mvsep_batch, "log"),
                patch.object(mvsep_batch, "get") as request,
            ):
                mvsep_batch.download(None, state, job, result)
            request.assert_not_called()
            self.assertEqual([item["stem"] for item in job["outputs"]], selected)
            self.assertFalse((song / "removed").exists())
            state["jobs"] = [job]
            state_file = base / "state.json"
            state_file.write_text(json.dumps(state))
            with patch.object(mvsep_batch, "STATE", state_file), patch.object(
                mvsep_batch, "BASE", base
            ), patch.object(mvsep_batch, "log"):
                mvsep_batch.mp3()
            self.assertTrue((song / "lead-guitar.mp3").is_file())
            self.assertTrue((song / "rhythm-guitar.mp3").is_file())

    def test_api_residual_is_not_downloaded(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            song = base / "test"
            song.mkdir()
            sf.write(
                song / "guitar.flac", np.full((10000, 2), 0.25), 44100, subtype="PCM_16"
            )
            state = {"download_residuals": False, "tracks": {"test": {"frames": 10000}}}
            result = {
                "data": {
                    "files": [
                        {"type": "other", "url": "https://example.invalid/unused"},
                        {"type": "guitar", "url": "https://example.invalid/complete"},
                    ]
                }
            }
            job = {"song": "test", "stem": "guitar"}
            with (
                patch.object(mvsep_batch, "BASE", base, create=True),
                patch.object(mvsep_batch, "save"),
                patch.object(mvsep_batch, "log"),
                patch.object(mvsep_batch, "get") as request,
            ):
                mvsep_batch.download(None, state, job, result)
            request.assert_not_called()
            self.assertEqual([item["stem"] for item in job["outputs"]], ["guitar"])
            self.assertFalse((song / "removed").exists())


if __name__ == "__main__":
    unittest.main()
