import base64
import hashlib
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import song_agent as agent
from song_agent_eval import isolated_bundle


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.source = self.root / "input.wav"
        self.source.write_bytes(b"synthetic recording")
        self.config = {
            "audio": agent.file_record(self.source),
            "assets": str(self.root),
            "start": None,
            "end": None,
        }
        self.runner = agent.Pipeline(self.root, self.config, None)
        self.enterContext(redirect_stdout(StringIO()))

    def cli_args(self, output):
        return [
            "song_agent",
            "run",
            str(self.source),
            str(output),
            "--assets-root",
            str(self.root),
            "--kind",
            "studio",
            "--title",
            "Test",
            "--version",
            "first",
            "--artist-song",
            "test-song",
        ]

    def test_guitar_fx_rejects_non_positive_or_non_finite_window(self):
        tone = self.root / "tone"
        tone.mkdir()
        (tone / "guitar_fx.py").write_text("")
        self.runner.results["separation"] = {
            "data": {"stem_paths": {"guitar": "guitar.flac"}}
        }
        self.runner.results["recording"] = {
            "data": {"audio": {"duration_seconds": 24.0}}
        }
        for value in (0, -1, "inf", "nan"):
            calibration = self.root / "calibration.json"
            calibration.write_text(json.dumps({"window_seconds": value}))
            self.runner.config["guitar_calibration"] = agent.file_record(calibration)
            with (
                patch.object(agent, "TONE", tone),
                self.assertRaisesRegex(ValueError, "window_seconds"),
            ):
                self.runner.fx(self.root, "guitar")

    def test_guitar_fx_rejects_subsecond_model_before_skipping_all_windows(self):
        calibration = self.root / "calibration.json"
        calibration.write_text(json.dumps({"window_seconds": 0.5}))
        self.runner.config["guitar_calibration"] = agent.file_record(calibration)
        self.runner.results["separation"] = {
            "data": {"stem_paths": {"guitar": "guitar.flac"}}
        }
        self.runner.results["recording"] = {
            "data": {"audio": {"duration_seconds": 24.0}}
        }
        with patch.object(self.runner, "command") as worker:
            self.runner.stage(
                "guitar_fx",
                (),
                "guitar_fx",
                [],
                lambda work: self.runner.fx(work, "guitar"),
            )
        worker.assert_not_called()
        receipt = self.runner.results["guitar_fx"]
        self.assertEqual(receipt["status"], "failed")
        self.assertIn("window_seconds", receipt["reason"])

    def test_missing_runtime_delivers_retryable_draft_without_measurements(self):
        output = self.root / "run"
        missing = str(self.root / "missing")
        args = self.cli_args(output) + [
            "--studio-python",
            missing,
            "--tone-python",
            missing,
        ]
        with patch.object(sys, "argv", args):
            self.assertEqual(agent.main(), 2)
        (draft,) = output.glob("drafts/*/draft.md")
        before = draft.read_bytes()
        self.assertIn("studio interpreter not installed", draft.read_text())
        claims = agent.read(draft.parent / "claims.json")
        for claim in claims.values():
            self.assertEqual(claim["provenance"]["status"], "unconfirmed")
            self.assertIn("unconfirmed", claim["values"])
        with patch.object(sys, "argv", args + ["--resume"]):
            self.assertEqual(agent.main(), 2)
        self.assertEqual(draft.read_bytes(), before)
        self.assertEqual(len(list(output.glob("recording/*/evidence.json"))), 2)
        self.assertEqual(len(list(output.glob("drafts/*/draft.md"))), 2)

    def test_reuse_requires_a_recording_and_no_second_trim(self):
        output = self.root / "run"
        base = self.cli_args(output)
        for args, reason in (
            (["--stem-bundle", "stems.json"], "requires its recording bundle"),
            (
                ["--recording-bundle", "recording.json", "--start", "0"],
                "source interval",
            ),
            (["--recording-bundle", "recording.json", "--end", "4"], "source interval"),
        ):
            with (
                self.subTest(args=args),
                patch.object(sys, "argv", base + args),
                redirect_stderr(StringIO()) as error,
                self.assertRaises(SystemExit) as failure,
            ):
                agent.main()
            self.assertEqual(failure.exception.code, 1)
            self.assertIn(reason, error.getvalue())
            self.assertFalse(output.exists())

    def test_reused_bundles_run_real_inspectors_and_preserve_the_prepared_clock(self):
        audio = self.root / "audio.flac"
        audio.write_bytes(
            base64.b64decode(
                "ZkxhQwAAACISABIAAAAOAAAQCsRC8AAArETSsSAZkBm2OdWn4rNGPpyXhAAALAwAAABMYXZmNjMuMS4xMD"
                "IBAAAAFAAAAGVuY29kZXI9TGF2ZjYzLjEuMTAy//hZGABrAAAAAAAAEIr/+FkYAWwAAAAAAACH///4WRgC"
                "ZQAAAAAAAL5l//hZGANiAAAAAAAAKRD/+FkYBHcAAAAAAADNUf/4WRgFcAAAAAAAAFok//hZGAZ5AAAAAA"
                "AAY77/+FkYB34AAAAAAAD0y//4WRgIUwAAAAAAACs5//h5GAkKQ3AAAAAAAACYhQ=="
            )
        )
        timeline = {
            "coordinate_system": "prepared-audio-seconds",
            "tempo": 120,
            "tempo_source": "user",
            "beats_per_bar": 2,
            "steps_per_beat": 1,
            "first_downbeat": {"seconds": 0, "method": "user"},
            "bars": [
                {
                    "bar": 1,
                    "start": 0,
                    "end": 1,
                    "beats": [0, 0.5],
                    "cell_starts": [0, 0.5],
                }
            ],
            "sections": [],
            "section_basis": "fixture",
            "key_sections": [{"start_bar": 1, "end_bar": 1, "name": "D minor"}],
        }
        canonical = json.dumps(timeline, sort_keys=True, separators=(",", ":")).encode()
        recording = {
            "schema_version": 1,
            "title": "Test",
            "recording_id": agent.digest(self.source),
            "timeline": timeline,
            "timeline_revision": hashlib.sha256(canonical).hexdigest(),
            "audio": {
                "path": audio.name,
                "sha256": agent.digest(audio),
                "duration_seconds": 1,
                "channels": 2,
                "sample_rate": 44100,
                "frames": 44100,
            },
            "source": {
                "kind": "prepared",
                "version": "first",
                "identity_basis": "original-sha256",
                "boundary_verified": True,
                "gain_db": 0,
                "trim_offset_seconds": 8,
                "trim_end_seconds": 9,
            },
        }
        manifest = self.root / "manifest.json"
        agent.save(manifest, recording)
        self.config.update(
            recording_bundle=agent.file_record(manifest),
            studio_python=sys.executable,
            version="first",
            source_url=None,
            separation_model="not-used",
        )
        runner = self.runner
        runner.stage("recording", (), "inspect-timeline", [], runner.recording)
        runner.stage("sections", ("recording",), "review", [], runner.sections)
        stem = isolated_bundle(self.root / "provided", runner.data("recording"), "bass")
        self.config["stem_bundle"] = agent.file_record(stem)
        runner.stage(
            "separation", ("recording",), "inspect-stems", [], runner.separation
        )

        for step, command in (
            ("recording", "inspect-timeline"),
            ("separation", "inspect-stems"),
        ):
            receipt = runner.results[step]
            self.assertEqual(receipt["status"], "complete", receipt.get("reason"))
            self.assertTrue(receipt["data"]["reused_bundle"])
            self.assertEqual([c["argv"][3] for c in receipt["commands"]], [command])
            self.assertEqual(receipt["source_time_range"]["start"], 8)
            self.assertEqual(receipt["source_time_range"]["end"], 9)
        claims = agent.claims(runner.results)
        values = claims[runner.results["separation"]["id"]]["values"]
        self.assertEqual(
            values["layer_presence"], {"bass": "supplied_isolated_benchmark"}
        )
        self.assertEqual(
            runner.data("sections")["key_sections"], timeline["key_sections"]
        )
        self.assertEqual(agent.digest(audio), recording["audio"]["sha256"])

    def test_basic_pitch_skips_percussion_and_requires_the_pinned_checkpoint(self):
        runner = self.runner
        checkpoint = self.root / "basic-pitch.onnx"
        checkpoint.write_bytes(b"model")
        self.config.update(
            checkpoint=agent.file_record(checkpoint), synth_pitch="combined"
        )
        runner.results["recording"] = {"data": {"manifest_path": "recording.json"}}
        stems = {"drum-kit-2": {}, "hh": {}, "synth-pad": {}, "guitar": {}}
        runner.results["separation"] = {
            "data": {"manifest_path": "stems.json", "stems": stems}
        }
        model_hash = self.config["checkpoint"]["sha256"]

        def transcribe(attempt, component, args):
            self.assertEqual(component, "studio")
            self.assertEqual(
                [args[i + 1] for i, a in enumerate(args) if a == "--stem"],
                ["synth-pad", "guitar"],
            )
            self.assertIn("--synth-pitch-combined", args)
            self.assertEqual(args[args.index("--checkpoint") + 1], str(checkpoint))
            folder = Path(args[args.index("--output") + 1])
            folder.mkdir()
            layers = []
            for name, pitch in (("guitar", 64), ("synth-pad", 53)):
                agent.save(folder / f"{name}.notes.json", {"notes": [{"pitch": pitch}]})
                (folder / f"{name}.mid").write_bytes(b"midi")
                layers.append(
                    {
                        "layer_id": name,
                        "note_count": 1,
                        "note_kind": "raw_model_spans",
                        "guitar_from_mix": name == "guitar",
                        "notes": {"path": f"{name}.notes.json"},
                        "midi": {"path": f"{name}.mid"},
                    }
                )
            agent.save(
                folder / "manifest.json",
                {
                    "transcription": {
                        "checkpoint_sha256": model_hash,
                        "synth_pitch_combined": True,
                    },
                    "layers": layers,
                },
            )

        def action(work):
            return runner.transcribe(work, "basic-pitch")

        with patch.object(runner, "command", side_effect=transcribe):
            runner.stage("notes", (), "transcribe", [], action)
            model_hash = "0" * 64
            with self.assertRaisesRegex(ValueError, "frozen model"):
                action(self.root)
        record = runner.results["notes"]
        self.assertEqual(record["status"], "complete")
        self.assertEqual(
            runner.data("notes")["layers"][0]["notes"]["data"], [{"pitch": 64}]
        )
        projected = agent.claims({"notes": record})[record["id"]]["values"]
        self.assertEqual(
            projected["layers"][0]["notes"],
            runner.data("notes")["layers"][0]["notes"]["absolute_path"],
        )
        self.assertTrue(Path(projected["layers"][0]["midi"]).is_file())
        text = "\n".join(agent.claim_lines("notes", projected))
        self.assertIn("combined: applied", text)
        self.assertEqual(text.count("release candidates remain unreviewed"), 1)

    def test_synth_window_excludes_crossing_notes_and_restores_source_offset(self):
        self.config["synth_factory_list"] = None
        runner = self.runner
        runner.results["recording"] = {
            "data": {
                "audio": {"duration_seconds": 24.0},
                "source": {"trim_offset_seconds": 5.5, "trim_end_seconds": 29.5},
            }
        }
        runner.results["separation"] = {"data": {"stem_paths": {"synth": "stem.flac"}}}
        notes = [
            {"start_seconds": start, "end_seconds": end}
            for start, end in [(0, 11.95), (7, 13), (14, 15)]
        ]
        runner.results["notes"] = {
            "data": {
                "layers": [
                    {
                        "layer_id": "synth",
                        "note_count": len(notes),
                        "notes": {"data": notes, "absolute_path": "notes.json"},
                    }
                ]
            }
        }
        plugin = "a" * 64

        def produce(work, component, args):
            folder = Path(args[4])
            folder.mkdir()
            if component == "studio":
                self.assertEqual(
                    args[1:4], ["song_synth_reference", "stem.flac", "notes.json"]
                )
                self.assertEqual(
                    args[5:],
                    ["--start", "12", "--length", "12", "--trailing-seconds", "0.1"],
                )
                (folder / "reference.wav").write_bytes(b"reference")
                (folder / "performance.mid").write_bytes(b"performance")
                receipt = work / "selection.json"
                agent.save(receipt, {"start": 12, "end": 24})
                return receipt
            self.assertEqual(component, "tone")
            self.assertEqual(args[1], "minifreak_lab.matcher")
            self.assertEqual(Path(args[2]).read_bytes(), b"reference")
            self.assertEqual(Path(args[3]).read_bytes(), b"performance")
            agent.save(
                folder / "manifest.json",
                {
                    "status": "partial",
                    "plugin_identity": f"test|{plugin}|v1",
                },
            )
            raise RuntimeError("validation incomplete")

        with patch.object(runner, "command", side_effect=produce):
            runner.stage("synth_tone", (), "matcher", [], runner.synth)
        record = runner.results["synth_tone"]
        self.assertEqual(record["status"], "partial")
        self.assertEqual(record["model_hash"], plugin)
        self.assertEqual(
            record["source_time_range"],
            {
                "start": 17.5,
                "end": 29.5,
                "coordinate_system": "original-input-seconds",
            },
        )
        claim = agent.claims({"synth_tone": record})[record["id"]]["values"]
        text = "\n".join(agent.claim_lines("synth_tone", claim))
        self.assertIn("Representative window: 12–24 s", text)
        self.assertIn("Factory source candidate: unconfirmed", text)

    def test_arrangement_distinguishes_phrase_counts_from_distinct_playing_roles(self):
        assignment = {"player": "A", "instrument": "keys"}
        row = {"source_instrument": "piano", "status": "assigned", **assignment}
        data = {
            "decisions": [
                row,
                row.copy(),
                {"source_instrument": "piano", "status": "omitted"},
            ],
            "non_band_coverage_available": False,
            "allocation": {"status": "candidate"},
            "requested_synth_pitch": "combined",
            "synth_pitch_combined": False,
        }
        self.runner.stage(
            "arrangement", (), "studio", [], lambda work: (data, [], None)
        )
        (claim,) = agent.claims(self.runner.results).values()
        self.assertEqual(claim["provenance"]["status"], "partial")
        values = claim["values"]
        self.assertEqual(values["non_band_coverage"], "unconfirmed")
        self.assertEqual(
            values["source_decisions"]["piano"],
            {
                "decisions": {"assigned": 2, "omitted": 1},
                "assignments": [assignment],
            },
        )
        lines = agent.claim_lines("arrangement", values)
        self.assertIn("- Arrangement synth pitch opt-in combined: unconfirmed.", lines)
