from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import unittest
from argparse import Namespace
from contextlib import chdir
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import imageio_ffmpeg
import numpy as np
import soundfile as sf

from stem_separation import local_separate, mvsep_batch
from stem_separation.registry import DEFAULT_REGISTRY, read_models
from stem_separation.separation_model_worker import model_sha256
from stem_separation.separation_orchestrator import (
    DEFAULT_PLAN,
    ROOT,
    collect_api,
    export_local,
    load_plan,
    local_first_jobs,
    make_mp3,
    prepare_api_fallback,
    run,
)


class SeparationRoutingTests(unittest.TestCase):
    def test_bundled_plan_resolves_local_paths_from_another_directory(self) -> None:
        with tempfile.TemporaryDirectory() as folder, chdir(folder):
            plan = load_plan(DEFAULT_PLAN)
            self.assertEqual(Path(plan["registry"]), DEFAULT_REGISTRY)
            models = read_models(Path(plan["registry"]))
            self.assertTrue(models)
            with chdir(ROOT):
                self.assertEqual(read_models(Path("config/separation-models.json")), models)
            self.assertTrue(Path(plan["work_dir"]).is_relative_to(ROOT / "runs"))
            self.assertEqual(plan["tracks"], {})
            self.assertEqual(plan["local_jobs"], [])
            self.assertEqual(plan["reused_outputs"], [])

    def test_bundled_plan_resolves_nonempty_paths(self) -> None:
        with tempfile.TemporaryDirectory() as folder, chdir(folder):
            root = Path(folder).resolve() / "studio"
            default = root / "config/plan.json"
            default.parent.mkdir(parents=True)
            fallback = root / "config/fallback.json"
            fallback.write_text(json.dumps({"tracks": {"song": {"path": "../runs/input.flac"}}}))
            default.write_text(
                json.dumps(
                    {
                        "registry": "config/separation-models.json",
                        "work_dir": "runs/work",
                        "api_work_dir": "runs/work/api",
                        "api_plan": "runs/work/api-plan.json",
                        "api_fallback_plan": "config/fallback.json",
                        "tracks": {
                            "song": {
                                "path": "runs/input.flac",
                                "instrument_map": "runs/instrument-map.json",
                            }
                        },
                        "local_jobs": [
                            {
                                "song": "song",
                                "input": "runs/input.flac",
                                "output": "runs/work/local",
                            }
                        ],
                        "reused_outputs": [
                            {
                                "flac": "runs/bass.flac",
                                "mp3": "runs/bass.mp3",
                                "provenance": "runs/delivery.json",
                            }
                        ],
                    }
                )
            )
            with (
                patch("stem_separation.separation_orchestrator.ROOT", root),
                patch("stem_separation.separation_orchestrator.DEFAULT_PLAN", default),
            ):
                plan = load_plan(default)
                self.assertEqual(Path(plan["registry"]), root / "config/separation-models.json")
                self.assertEqual(Path(plan["work_dir"]), root / "runs/work")
                self.assertEqual(Path(plan["api_work_dir"]), root / "runs/work/api")
                self.assertEqual(Path(plan["api_plan"]), root / "runs/work/api-plan.json")
                self.assertEqual(Path(plan["api_fallback_plan"]), fallback)
                track = plan["tracks"]["song"]
                self.assertEqual(Path(track["path"]), root / "runs/input.flac")
                self.assertEqual(Path(track["instrument_map"]), root / "runs/instrument-map.json")
                template = json.loads(fallback.read_text())
                self.assertEqual(
                    (fallback.parent / template["tracks"]["song"]["path"]).resolve(),
                    Path(track["path"]).resolve(),
                )
                job = plan["local_jobs"][0]
                self.assertEqual(job["input"], track["path"])
                self.assertEqual(Path(job["output"]), root / "runs/work/local")
                output = plan["reused_outputs"][0]
                for key, name in (
                    ("flac", "bass.flac"),
                    ("mp3", "bass.mp3"),
                    ("provenance", "delivery.json"),
                ):
                    self.assertEqual(Path(output[key]), root / "runs" / name)

            custom = Path("custom.json")
            value = {"registry": "my-registry.json", "work_dir": "my-runs"}
            custom.write_text(json.dumps(value))
            self.assertEqual(load_plan(custom), value)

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
            track = {"sha256": "input-digest"}
            job = {
                "song": "test",
                "stem": "guitar",
                "settings": {"sep_type": 31},
                "status": "waiting",
                "hash": "saved",
            }
            job["request_sha256"] = mvsep_batch.request_sha256(job, track)
            state.write_text(
                json.dumps(
                    {
                        "status": "prepared",
                        "jobs": [job],
                        "tracks": {"test": track},
                    }
                )
            )
            with (
                patch.dict(mvsep_batch.os.environ, {"MVSEP_API_TOKEN": "test-env-token"}),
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
                        "outputs": [{"stem": "guitar", "listening_review": "not_reviewed"}],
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
            mp3 = make_mp3(Path(track["path"]))
            for stem in ["guitar", "drums"]:
                plan["reused_outputs"].append(
                    {
                        "song": "test",
                        "stem": stem,
                        "input_sha256": track["sha256"],
                        "flac": track["path"],
                        "mp3": str(mp3),
                        "flac_sha256": track["sha256"],
                        "mp3_sha256": hashlib.sha256(mp3.read_bytes()).hexdigest(),
                        "model_settings": {"sep_type": 31, "output_format": 2, "is_demo": 0},
                    }
                )
            with (
                patch("stem_separation.separation_orchestrator.ensure_api") as api,
                patch("stem_separation.separation_orchestrator.subprocess.run") as worker,
            ):
                run(plan, {})
            api.assert_not_called()
            worker.assert_not_called()
            state = json.loads((Path(folder) / "workflow.json").read_text())
            self.assertEqual(state["api_status"], "not_needed")
            self.assertEqual(state["listening_review"], "not_reviewed")

    def test_resume_preserves_complete_state_for_legacy_mp3(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            plan = self.make_plan(base)
            track = plan["tracks"]["test"]
            track["targets"] = track["targets"][:1]
            plan["local_jobs"][0]["targets"] = ["guitar"]
            model = {"id": "model", "assets": [], "environment": "test", "targets": ["guitar"]}
            flac = base / "guitar.flac"
            mp3 = flac.with_suffix(".mp3")
            samples = np.random.default_rng(5).uniform(-0.95, 0.95, (10000, 2))
            sf.write(flac, samples, 44100, subtype="PCM_24")
            subprocess.run(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-nostdin",
                    "-v",
                    "error",
                    "-i",
                    str(flac),
                    "-c:a",
                    "libmp3lame",
                    "-b:a",
                    "320k",
                    str(mp3),
                ],
                check=True,
            )
            info = sf.info(mp3)
            self.assertEqual((info.format, info.samplerate, info.channels), ("MP3", 44100, 2))
            self.assertLessEqual(abs(len(sf.read(mp3)[0]) - len(samples)), 2)
            record = {
                "stem": "guitar",
                "flac": str(flac),
                "mp3": str(mp3),
                "flac_sha256": hashlib.sha256(flac.read_bytes()).hexdigest(),
                "mp3_sha256": hashlib.sha256(mp3.read_bytes()).hexdigest(),
            }
            state_path = base / "workflow.json"
            state_path.write_text(
                json.dumps(
                    {
                        "status": "partial",
                        "technical_status": "complete",
                        "api_status": "not_needed",
                        "plan_sha256": hashlib.sha256(
                            json.dumps(plan, sort_keys=True).encode()
                        ).hexdigest(),
                        "jobs": {
                            "test-model": {
                                "status": "complete",
                                "input_sha256": track["sha256"],
                                "model_sha256": model_sha256(model),
                                "outputs": [record],
                            }
                        },
                    }
                )
            )

            with (
                patch("stem_separation.separation_orchestrator.ensure_api") as api,
                patch("stem_separation.separation_orchestrator.subprocess.run") as process,
            ):
                run(plan, {"model": model}, max_paid_jobs=1)
                process.assert_not_called()
                api.assert_not_called()

            state = json.loads(state_path.read_text())
            self.assertEqual(state["technical_status"], "complete")
            self.assertEqual(state["api_status"], "not_needed")
            job = state["jobs"]["test-model"]
            self.assertEqual((job["status"], job["outputs"]), ("complete", [record]))
            self.assertTrue(mp3.samefile(base / "by-part/test/guitar/model.mp3"))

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
            sf.write(output / "guitar.wav", np.zeros((10000, 2)), 44100, subtype="FLOAT")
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
                sf.write(song / f"{stem}.flac", np.full((10000, 2), 0.25), 44100, subtype="PCM_16")
            state: dict[str, Any] = {
                "download_residuals": False,
                "tracks": {"test": {"frames": 10000}},
            }
            result = {
                "data": {
                    "files": [
                        {"type": stem, "url": "https://example.invalid/unused"}
                        for stem in [*selected, "all-guitar", "no-guitar"]
                    ]
                }
            }
            job: dict[str, Any] = {
                "song": "test",
                "stem": "lead-guitar",
                "selected_outputs": selected,
                "outputs": [
                    {
                        "stem": stem,
                        "sha256": hashlib.sha256((song / f"{stem}.flac").read_bytes()).hexdigest(),
                    }
                    for stem in selected
                ],
            }
            with (
                patch.object(mvsep_batch, "BASE", base),
                patch.object(mvsep_batch, "save"),
                patch.object(mvsep_batch, "log"),
                patch.object(mvsep_batch, "get") as request,
            ):
                mvsep_batch.download(Mock(), state, job, result)
            request.assert_not_called()
            self.assertEqual([item["stem"] for item in job["outputs"]], selected)
            self.assertFalse((song / "removed").exists())
            state["jobs"] = [job]
            state_file = base / "state.json"
            state_file.write_text(json.dumps(state))
            with (
                patch.object(mvsep_batch, "STATE", state_file),
                patch.object(mvsep_batch, "BASE", base),
                patch.object(mvsep_batch, "log"),
            ):
                mvsep_batch.mp3()
            self.assertTrue((song / "lead-guitar.mp3").is_file())
            self.assertTrue((song / "rhythm-guitar.mp3").is_file())

    def test_api_residual_is_not_downloaded(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            song = base / "test"
            song.mkdir()
            sf.write(song / "guitar.flac", np.full((10000, 2), 0.25), 44100, subtype="PCM_16")
            state = {"download_residuals": False, "tracks": {"test": {"frames": 10000}}}
            result = {
                "data": {
                    "files": [
                        {"type": "other", "url": "https://example.invalid/unused"},
                        {"type": "guitar", "url": "https://example.invalid/complete"},
                    ]
                }
            }
            job: dict[str, Any] = {
                "song": "test",
                "stem": "guitar",
                "outputs": [
                    {
                        "stem": "guitar",
                        "sha256": hashlib.sha256((song / "guitar.flac").read_bytes()).hexdigest(),
                    }
                ],
            }
            with (
                patch.object(mvsep_batch, "BASE", base, create=True),
                patch.object(mvsep_batch, "save"),
                patch.object(mvsep_batch, "log"),
                patch.object(mvsep_batch, "get") as request,
            ):
                mvsep_batch.download(Mock(), state, job, result)
            request.assert_not_called()
            self.assertEqual([item["stem"] for item in job["outputs"]], ["guitar"])
            self.assertFalse((song / "removed").exists())

    def test_partial_local_stem_survives_and_mp3_recovers_offline(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            plan = self.make_plan(base)
            models = {
                "model": {
                    "id": "model",
                    "assets": [],
                    "environment": "test",
                    "targets": ["drums", "guitar"],
                }
            }

            def worker(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[Any]:
                if "--job" in command:
                    for stem, level in [("drums", 0.25), ("guitar", 0.0)]:
                        sf.write(
                            base / "local" / f"{stem}.wav",
                            np.full((10000, 2), level),
                            44100,
                            subtype="FLOAT",
                        )
                    return subprocess.CompletedProcess(command, 0)
                return actual_subprocess(command, **kwargs)

            actual_subprocess = subprocess.run
            with (
                patch(
                    "stem_separation.separation_orchestrator.subprocess.run",
                    side_effect=worker,
                ) as process,
                patch("stem_separation.separation_orchestrator.ensure_api") as api,
            ):
                run(plan, models)
                for damage in ("missing", "corrupt"):
                    mp3 = base / "local" / "drums.mp3"
                    if damage == "missing":
                        mp3.unlink()
                    else:
                        mp3.write_bytes(b"not audio")
                    run(plan, models)
                    self.assertEqual(sf.info(mp3).frames, 10000)
                self.assertEqual(
                    sum("--job" in call.args[0] for call in process.call_args_list),
                    1,
                )
                api.assert_not_called()

            state = json.loads((base / "workflow.json").read_text())
            self.assertEqual(state["api_fallback_targets"], [{"song": "test", "stem": "guitar"}])
            self.assertEqual(state["api_status"], "budget_blocked")
            self.assertEqual(state["technical_status"], "partial")
            self.assertEqual(
                [item["stem"] for item in state["jobs"]["test-model"]["outputs"]], ["drums"]
            )
            self.assertTrue(mp3.samefile(base / "by-part/test/drums/model.mp3"))

            models["model"]["device"] = "changed"
            run(plan, models)
            stale = json.loads((base / "workflow.json").read_text())
            self.assertIn("Saved local output identity differs", stale["error"])
            self.assertEqual(stale["technical_status"], "partial")
            self.assertTrue((base / "local/drums.flac").exists())

    def test_mp3_only_failure_preserves_flac_and_blocks_paid_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            plan = self.make_plan(base)
            plan["local_jobs"][0]["targets"] = ["guitar"]
            models = {
                "model": {
                    "id": "model",
                    "assets": [],
                    "environment": "test",
                    "targets": ["guitar"],
                }
            }
            actual_subprocess = subprocess.run
            calls = 0

            def worker(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[Any]:
                nonlocal calls
                if "--job" not in command:
                    return actual_subprocess(command, **kwargs)
                calls += 1
                sf.write(base / "local" / "guitar.wav", np.full((10000, 2), 0.25), 44100)
                return subprocess.CompletedProcess(command, 0)

            state_path = base / "workflow.json"
            with (
                patch(
                    "stem_separation.separation_orchestrator.subprocess.run",
                    side_effect=worker,
                ),
                patch(
                    "stem_separation.separation_orchestrator.prepare_api_fallback",
                    wraps=prepare_api_fallback,
                ) as fallback,
                patch(
                    "stem_separation.separation_orchestrator.ensure_api", return_value=False
                ) as api,
            ):
                with patch(
                    "stem_separation.separation_orchestrator.make_mp3",
                    side_effect=RuntimeError("MP3 conversion failed verification: guitar.mp3"),
                ) as encode:
                    for attempt, error in enumerate(
                        ("MP3 delivery needs recovery", "Could not restore MP3 from valid FLAC"),
                        start=1,
                    ):
                        run(plan, models, max_paid_jobs=1)
                        self.assertEqual(encode.call_count, attempt)
                        fallback.assert_not_called()
                        api.assert_not_called()
                        state = json.loads(state_path.read_text())
                        self.assertEqual(state["technical_status"], "partial")
                        self.assertIn(error, state["error"])
                        self.assertFalse(Path(plan["api_plan"]).exists())
                        job = state["jobs"]["test-model"]
                        self.assertEqual(job["status"], "failed")
                        guitar = next(item for item in job["outputs"] if item["stem"] == "guitar")
                        self.assertIsNone(guitar["mp3_sha256"])
                        flac = Path(guitar["flac"])
                        self.assertEqual(sf.info(flac).frames, 10000)
                        self.assertEqual(
                            guitar["flac_sha256"], hashlib.sha256(flac.read_bytes()).hexdigest()
                        )
                run(plan, models, max_paid_jobs=1)
                self.assertEqual(calls, 1)
                fallback.assert_called_once()
                api.assert_called_once_with(plan, 1)

            state = json.loads(state_path.read_text())
            self.assertEqual(state["technical_status"], "partial")
            self.assertEqual(state["api_status"], "budget_blocked")
            self.assertEqual(state["api_fallback_targets"], [{"song": "test", "stem": "drums"}])
            guitar = state["jobs"]["test-model"]["outputs"][0]
            mp3 = Path(guitar["mp3"])
            self.assertEqual(guitar["mp3_sha256"], hashlib.sha256(mp3.read_bytes()).hexdigest())
            self.assertTrue(mp3.samefile(base / "by-part/test/guitar/model.mp3"))

    def test_direct_local_manifest_repairs_mp3_without_loading_model(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            source = base / "input.flac"
            output = base / "stems"
            output.mkdir()
            samples = np.full((10000, 2), 0.25)
            sf.write(source, samples, 44100)
            flac = output / "guitar.flac"
            sf.write(flac, samples, 44100)
            mp3 = output / "guitar.mp3"
            mp3.write_bytes(b"corrupted")
            model = {"id": "model", "assets": [], "targets": ["guitar"]}
            from stem_separation.separation_model_worker import file_sha256, model_sha256

            manifest = {
                "status": "completed",
                "input_sha256": file_sha256(source),
                "model_sha256": model_sha256(model),
                "targets": ["guitar"],
                "stems": [
                    {
                        "name": "guitar",
                        "flac": str(flac),
                        "mp3": str(mp3),
                        "flac_sha256": file_sha256(flac),
                        "mp3_sha256": "previous",
                        "duration_seconds": 10000 / 44100,
                    },
                ],
            }
            path = output / "manifest.json"
            path.write_text(json.dumps(manifest))
            args = Namespace(
                model="guitar-bsroformer", input=source, output=output, targets=["guitar"]
            )
            with patch.object(local_separate, "load_model") as load:
                local_separate.run(args, model)
            load.assert_not_called()
            self.assertEqual(sf.info(mp3).frames, 10000)
            self.assertEqual(
                json.loads(path.read_text())["stems"][0]["mp3_sha256"], file_sha256(mp3)
            )

    def test_saved_api_job_can_be_polled_without_authorizing_new_job(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            (base / "test").mkdir()
            prepared = base / "saved.flac"
            sf.write(prepared, np.full((10000, 2), 0.25), 44100, subtype="PCM_16")
            state_path = base / "state.json"
            jobs: list[dict[str, Any]] = [
                {
                    "song": "test",
                    "stem": "guitar",
                    "status": "waiting",
                    "hash": "saved",
                    "settings": {"sep_type": 31},
                },
                {"song": "test", "stem": "drums", "status": "pending"},
            ]
            track = {"sha256": "input-digest", "frames": 10000}
            state = {
                "status": "running",
                "jobs": jobs,
                "download_residuals": False,
                "tracks": {"test": track},
            }
            jobs[0]["request_sha256"] = mvsep_batch.request_sha256(jobs[0], track)
            state_path.write_text(json.dumps(state))
            result = {
                "status": "done",
                "data": {
                    "files": [
                        {"type": "guitar", "url": "https://example.invalid/saved"},
                    ]
                },
            }
            response = Mock()
            response.__enter__ = Mock(return_value=response)
            response.__exit__ = Mock(return_value=False)
            response.iter_content.return_value = [prepared.read_bytes()]
            with (
                patch.object(mvsep_batch, "BASE", base),
                patch.object(mvsep_batch, "STATE", state_path),
                patch.object(mvsep_batch, "read_token", return_value="token"),
                patch.object(mvsep_batch, "get_json", return_value=result) as get_json,
                patch.object(mvsep_batch, "get", return_value=response),
                patch.object(mvsep_batch, "submit") as submit,
            ):
                mvsep_batch.run()
            self.assertEqual(get_json.call_args.args[1:], ("/separation/get", {"hash": "saved"}))
            submit.assert_not_called()
            final = json.loads(state_path.read_text())
            self.assertEqual(final["status"], "budget_blocked")
            self.assertEqual(final["jobs"][0]["hash"], "saved")
            self.assertEqual(final["jobs"][0]["status"], "downloaded")
            self.assertEqual(final["jobs"][1]["status"], "pending")

    def test_legacy_api_resume_without_bound_settings_stops_before_credentials(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            state_path = base / "state.json"
            state = {
                "status": "running",
                "jobs": [
                    {
                        "song": "test",
                        "stem": "guitar",
                        "status": "waiting",
                        "hash": "saved",
                        "settings": {"sep_type": 31},
                    }
                ],
                "tracks": {"test": {"sha256": "input-digest"}},
            }
            state_path.write_text(json.dumps(state))
            with (
                patch.object(mvsep_batch, "BASE", base),
                patch.object(mvsep_batch, "STATE", state_path),
                patch.object(mvsep_batch, "read_token") as read_token,
                patch.object(mvsep_batch.subprocess, "Popen") as launch,
            ):
                for action in (mvsep_batch.run, mvsep_batch.launch):
                    with self.assertRaisesRegex(RuntimeError, "matching input and settings"):
                        action()
            read_token.assert_not_called()
            launch.assert_not_called()
            self.assertEqual(json.loads(state_path.read_text()), state)

    def test_download_does_not_follow_existing_partial_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            song = base / "test"
            song.mkdir()
            source = base / "source.flac"
            sf.write(source, np.full((10000, 2), 0.25), 44100, subtype="PCM_16")
            original = source.read_bytes()
            (song / "guitar.partial").symlink_to(source)
            response = Mock()
            response.__enter__ = Mock(return_value=response)
            response.__exit__ = Mock(return_value=False)
            response.iter_content.return_value = [original]
            state = {"tracks": {"test": {"frames": 10000}}}
            job = {"song": "test", "stem": "guitar"}
            result = {
                "data": {
                    "files": [
                        {"type": "guitar", "url": "https://example.invalid/stem"},
                    ]
                }
            }
            with (
                patch.object(mvsep_batch, "BASE", base),
                patch.object(mvsep_batch, "get", return_value=response),
                patch.object(mvsep_batch, "save"),
            ):
                mvsep_batch.download(Mock(), state, job, result)
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual((song / "guitar.flac").read_bytes(), original)

    def test_api_collection_rebuilds_unbound_mp3_from_verified_flac(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            source, alternate, mp3 = (
                base / name for name in ("guitar.flac", "alternate.flac", "guitar.mp3")
            )
            sf.write(source, np.full((10000, 2), 0.25), 44100, subtype="PCM_16")
            sf.write(alternate, np.full((10000, 2), 0.50), 44100, subtype="PCM_16")
            make_mp3(alternate, mp3)
            unrelated = mp3.read_bytes()
            state = {
                "tracks": {"test": {"frames": 10000}},
                "jobs": [
                    {
                        "song": "test",
                        "stem": "guitar",
                        "status": "downloaded",
                        "settings": {"sep_type": 31},
                        "outputs": [
                            {
                                "stem": "guitar",
                                "path": str(source),
                                "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                            },
                        ],
                    },
                ],
            }
            self.assertEqual(collect_api({"work_dir": str(base)}, state), {("test", "guitar")})
            self.assertNotEqual(mp3.read_bytes(), unrelated)
            self.assertTrue(mp3.samefile(base / "by-part/test/guitar/mvsep-31__guitar.mp3"))

    def test_validation_retries_recovered_assets_and_rejects_changed_model(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            plan = self.make_plan(base)
            checkpoint = base / "checkpoint.bin"
            model = {
                "id": "model",
                "assets": [],
                "environment": "test",
                "checkpoint": str(checkpoint),
            }
            path = base / "model-validation.json"
            with patch(
                "stem_separation.separation_orchestrator.subprocess.run",
                return_value=Mock(returncode=0),
            ) as worker:
                run(plan, {"model": model}, validate=True)
                worker.assert_not_called()
                checkpoint.write_bytes(b"recovered checkpoint")
                run(plan, {"model": model}, validate=True)
                worker.assert_called_once()
                self.assertEqual(json.loads(path.read_text())["status"], "complete")
                checkpoint.write_bytes(b"changed checkpoint")
                run(plan, {"model": model}, validate=True)
                worker.assert_called_once()
            self.assertIn(
                "Saved local output identity differs", json.loads(path.read_text())["error"]
            )

    def test_non_local_first_resume_cannot_pass_with_invalid_saved_stem(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            plan = self.make_plan(base)
            plan.pop("execution_order")
            model = {"id": "model", "assets": [], "environment": "test"}
            source = Path(plan["tracks"]["test"]["path"])
            source_digest = hashlib.sha256(source.read_bytes()).hexdigest()
            from stem_separation.separation_model_worker import model_sha256

            path = base / "workflow.json"
            path.write_text(
                json.dumps(
                    {
                        "status": "complete",
                        "jobs": {
                            "test-model": {
                                "status": "complete",
                                "input_sha256": source_digest,
                                "model_sha256": model_sha256(model),
                                "outputs": [
                                    {
                                        "flac": str(base / "missing.flac"),
                                        "mp3": str(base / "missing.mp3"),
                                        "flac_sha256": "expected",
                                    },
                                ],
                            }
                        },
                    }
                )
            )
            with patch("stem_separation.separation_orchestrator.subprocess.run") as worker:
                run(plan, {"model": model})
            worker.assert_not_called()
            self.assertEqual(json.loads(path.read_text())["status"], "partial")
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), source_digest)

    def test_default_direct_batch_never_contacts_api(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            state_path = base / "state.json"
            job = {"status": "pending"}
            state = {"status": "prepared", "jobs": [job]}
            state_path.write_text(json.dumps(state))
            session = Mock()
            with (
                patch.object(mvsep_batch, "BASE", base),
                patch.object(mvsep_batch, "STATE", state_path),
                patch.object(mvsep_batch, "read_token") as read_token,
                patch.object(mvsep_batch, "get_json") as request,
                patch.object(mvsep_batch.subprocess, "Popen") as process,
            ):
                mvsep_batch.launch()
                mvsep_batch.run()
                with self.assertRaisesRegex(RuntimeError, "No paid MVSep job authorized"):
                    mvsep_batch.submit(session, "token", state, job)
            read_token.assert_not_called()
            request.assert_not_called()
            process.assert_not_called()
            session.post.assert_not_called()

    def test_paid_submission_binds_settings_and_counts_uncertain_requests(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            source = base / "input.flac"
            source.write_bytes(b"prepared input")
            settings = {"sep_type": 31}
            job = {"song": "test", "stem": "guitar", "settings": settings, "status": "pending"}
            track = {"path": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
            job["request_sha256"] = mvsep_batch.request_sha256(job, track)
            state = {"jobs": [job], "tracks": {"test": track}}
            session = Mock()
            with (
                patch.object(mvsep_batch, "save"),
                patch.object(mvsep_batch, "get_json", return_value={"success": True}) as account,
            ):
                settings["sep_type"] = 20
                with self.assertRaisesRegex(RuntimeError, "identity"):
                    mvsep_batch.submit(session, "token", state, job, 1)
                account.assert_not_called()
                settings["sep_type"] = 31
                session.post.side_effect = mvsep_batch.requests.Timeout
                with self.assertRaisesRegex(RuntimeError, "response uncertain"):
                    mvsep_batch.submit(session, "token", state, job, 1)
                self.assertFalse(mvsep_batch.can_submit(state, 1))
                with self.assertRaisesRegex(RuntimeError, "outcome is uncertain"):
                    mvsep_batch.submit(session, "token", state, job, 2)
            session.post.assert_called_once()


if __name__ == "__main__":
    unittest.main()
