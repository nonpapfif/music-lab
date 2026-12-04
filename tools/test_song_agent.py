"""Offline contract and integrity checks for the song evidence entry point."""

import json
import os
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import song_agent as agent
import song_agent_round2_eval as round2
from song_agent_arrangement_eval import normalized_source


class EvidenceTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.audio = self.root / "source.wav"
        self.audio.write_bytes(b"source")
        self.config = {
            "audio": agent.file_record(self.audio),
            "title": "Test song",
            "artist_song": "test-song",
            "kind": "studio",
            "version": "test-version",
            "assets": str(self.root),
            "start": 2.0,
            "end": 6.0,
        }

    def runner(self):
        return agent.Pipeline(self.root, self.config, None)

    def test_section_claims_retain_repeat_group_and_candidate_label(self):
        data = {
            "basis": "beat-synchronous spectral recurrence",
            "sections": [
                {
                    "name": "Chorus candidate",
                    "start_bar": 5,
                    "end_bar": 12,
                    "start": 8.0,
                    "end": 24.0,
                    "evidence": {"repeat_group": 2, "functional_label": "chorus"},
                },
                {
                    "name": "Section 2",
                    "start_bar": 13,
                    "end_bar": 16,
                    "start": 24.0,
                    "end": 32.0,
                },
            ],
        }
        for step in ("sections", "refined_sections"):
            lines = agent.claim_lines(step, data)
            self.assertIn("Chorus candidate", lines[1])
            self.assertIn("repeat group 2", lines[1])
            self.assertIn("8.000–24.000 s", lines[1])
            self.assertNotIn("repeat group", lines[2])
        self.assertIsNone(agent.section_model_hash(data["sections"]))
        for section in data["sections"]:
            section.setdefault("evidence", {})["functional_model_sha256"] = "a" * 64
        self.assertEqual(agent.section_model_hash(data["sections"]), "a" * 64)
        data["sections"][1]["evidence"]["functional_model_sha256"] = "b" * 64
        self.assertIsNone(agent.section_model_hash(data["sections"]))
        data["sections"][1]["evidence"] = None
        self.assertIsNone(agent.section_model_hash(data["sections"]))
        self.assertNotIn("repeat group", agent.claim_lines("sections", data)[2])

    def test_refined_sections_reuses_declared_meter_map(self):
        runner = self.runner()
        mapping = {"changes": [{"measure": 2, "beats": 7}], "swing": 2 / 3}
        timeline = {
            "beats_per_bar": 4, "steps_per_beat": 4, "tempo": 120,
            "tempo_source": "user", "first_downbeat": {"method": "user", "seconds": 0},
            "meter_map": mapping, "bars": [{"bar": 1, "beats_per_bar": 4}],
            "sections": [], "section_basis": "test", "section_evidence_sha256": "a" * 64,
        }
        recording = {
            "audio": {"sha256": agent.digest(self.audio)}, "audio_path": str(self.audio),
            "recording_id": agent.digest(self.audio), "title": "Test song",
            "source": {"gain_db": 0, "identity_basis": "prepared-sha256",
                       "trim_offset_seconds": 0, "trim_end_seconds": 5.5},
            "timeline": timeline, "timeline_revision": "b" * 64,
        }
        runner.results["recording"] = {"data": recording}
        runner.results["dsp"] = {"data": {"manifest_path": str(self.root / "dsp.json")}}
        receipt = self.root / "receipt.json"
        agent.save(receipt, recording)
        calls = []

        def command(work, component, args):
            calls.append(args)
            if args[1] == "recording_timeline":
                self.assertEqual(agent.read(Path(args[args.index("--meter-map") + 1])), mapping)
            return receipt

        with patch.object(runner, "command", side_effect=command):
            data, files, _ = runner.refined_sections(self.root)
        self.assertEqual(len(calls), 2)
        self.assertEqual(data["prior_timeline_revision"], recording["timeline_revision"])
        self.assertIn(self.root / "meter-map.json", files)

    def key_report(self, candidate):
        return {
            "key_candidate": candidate,
            "source_path": str(self.audio.resolve()),
            "source_sha256": agent.digest(self.audio),
            "model_sha256": "a" * 64,
            "human_listening": "not_verified",
        }

    def test_saved_receipt_cannot_invent_unmeasured_key(self):
        def action(work):
            report = work / "001.stdout"
            data = self.key_report(None)
            agent.save(report, data)
            return data, [report], data["model_sha256"]

        runner = self.runner()
        runner.stage("key", (), "song_key", [], action)
        record = runner.results["key"]
        receipt = self.root / record["id"] / "evidence.json"
        raw = Path(record["artifacts"][0]["path"])
        raw_hash = agent.digest(raw)
        agent.save(self.root / "run.json", self.config)
        evidence = agent.claims(runner.results)
        draft = agent.draft(self.root, self.config, evidence, None, None)
        selection = self.root / "selection.json"
        agent.save(selection, {"evidence_order": list(evidence)})
        argv = ["song_agent.py", "synthesize", str(draft.parent), str(selection)]
        record["data"]["key_candidate"] = "E major"
        receipt.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "Saved evidence receipt changed"):
            self.runner().stage("key", (), "song_key", [], action)
        with (
            patch.object(sys, "argv", argv),
            redirect_stderr(StringIO()),
            self.assertRaises(SystemExit) as failure,
        ):
            agent.main()
        self.assertEqual(failure.exception.code, 1)
        self.assertFalse(list(draft.parent.glob("agent-*.md")))
        self.assertEqual(agent.digest(raw), raw_hash)
        self.assertIsNone(agent.read(raw)["key_candidate"])
        self.assertIn("Global key candidate: unconfirmed", draft.read_text())

        # Even a matching receipt checksum does not justify a contradictory key.
        receipt.with_suffix(".sha256").write_text(agent.digest(receipt))
        with self.assertRaisesRegex(ValueError, "disagrees with verified producer"):
            self.runner().stage("key", (), "song_key", [], action)
        receipt.with_suffix(".sha256").unlink()
        with self.assertRaisesRegex(ValueError, "Unverified evidence receipt"):
            self.runner().stage("key", (), "song_key", [], action)

    def test_recoverable_fx_window_is_partial_and_retried(self):
        self.config.update(vocal_calibration=None, bpm=None)
        calls = []

        def run_fx():
            runner = self.runner()
            runner.results["recording"] = {
                "data": {"audio": {"duration_seconds": 32.0}}
            }
            runner.results["separation"] = {
                "data": {"stem_paths": {"vocals": str(self.audio)}}
            }

            def command(work, component, args):
                start = float(args[args.index("--start") + 1])
                duration = float(args[args.index("--duration") + 1])
                calls.append(start)
                if len(calls) == 2:
                    raise RuntimeError("Tool exited 75")
                report = Path(args[3])
                agent.save(
                    report, {"start": start, "duration": duration, "presence": {}}
                )
                return report

            with patch.object(runner, "command", side_effect=command):
                runner.stage(
                    "vocal_fx", (), "vocal_fx", [], lambda p: runner.fx(p, "vocal")
                )
            return runner.results["vocal_fx"]

        first = run_fx()
        self.assertEqual(first["status"], "partial")
        self.assertEqual(first["data"]["windows"][1]["status"], "unconfirmed")
        draft_values = agent.claims({"vocal_fx": first})[first["id"]]["values"]
        self.assertIn("Tool exited 75", str(draft_values))
        path = self.root / first["id"] / "evidence.json"
        before = path.read_bytes()
        second = run_fx()
        self.assertEqual(second["status"], "complete")
        self.assertNotEqual(second["id"], first["id"])
        self.assertEqual(calls, [0.0, 30.0, 0.0, 30.0])
        self.assertEqual(path.read_bytes(), before)
        self.assertTrue(
            all(w["status"] == "candidate" for w in second["data"]["windows"])
        )

    def test_quiet_guitar_windows_complete_but_transient_errors_retry(self):
        marker = self.root / "transient-fired"
        calls = self.root / "calls.txt"
        wrapper = self.root / "tone-wrapper"
        wrapper.write_text(
            f"#!{sys.executable}\n"
            "import json,sys\n"
            "from pathlib import Path\n"
            "start=float(sys.argv[sys.argv.index('--start')+1])\n"
            "duration=float(sys.argv[sys.argv.index('--duration')+1])\n"
            f"with Path({str(calls)!r}).open('a') as out: out.write(str(start)+'\\n')\n"
            "if start==12.0:\n"
            "    print('ValueError: Signal too quiet to analyze',file=sys.stderr)\n"
            "    sys.exit(1)\n"
            f"marker=Path({str(marker)!r})\n"
            "if start==24.0 and not marker.exists():\n"
            "    marker.touch()\n"
            "    print('ValueError: Signal too quiet to analyze',file=sys.stderr)\n"
            "    sys.exit(75)\n"
            "print(json.dumps({'start_s':start,'duration_s':duration,'estimates':{}}))\n"
        )
        wrapper.chmod(0o755)
        self.config.update(tone_python=str(wrapper), guitar_calibration=None, bpm=None)

        def run_fx():
            runner = self.runner()
            runner.results["recording"] = {
                "data": {"audio": {"duration_seconds": 36.0}}
            }
            runner.results["separation"] = {
                "data": {"stem_paths": {"guitar": str(self.audio)}}
            }
            runner.stage(
                "guitar_fx", (), "guitar_fx", [], lambda work: runner.fx(work, "guitar")
            )
            return runner.results["guitar_fx"]

        first = run_fx()
        self.assertEqual(first["status"], "partial")
        self.assertIs(first["data"]["windows"][1]["retryable"], False)
        self.assertIs(first["data"]["windows"][2]["retryable"], True)
        second = run_fx()
        self.assertEqual(second["status"], "complete")
        quiet = second["data"]["windows"][1]
        self.assertEqual(quiet["status"], "unconfirmed")
        self.assertIn("Signal too quiet to analyze", quiet["reason"])
        self.assertNotIn("report", quiet)
        stderr = str(Path(second["commands"][1]["stderr"]).resolve())
        self.assertIn(stderr, [item["path"] for item in second["artifacts"]])
        evidence = agent.claims({"guitar_fx": second})
        self.assertIn(
            "Signal too quiet to analyze",
            agent.note(self.config, evidence, list(evidence)),
        )
        before = calls.read_text()
        third = run_fx()
        self.assertEqual(third["id"], second["id"])
        self.assertEqual(calls.read_text(), before)

    def test_all_quiet_guitar_windows_do_not_create_effect_findings(self):
        wrapper = self.root / "quiet-wrapper"
        wrapper.write_text(
            "#!/bin/sh\nprintf '%s\\n' 'ValueError: Signal too quiet to analyze' >&2\nexit 1\n"
        )
        wrapper.chmod(0o755)
        self.config.update(tone_python=str(wrapper), guitar_calibration=None, bpm=None)
        runner = self.runner()
        runner.results["recording"] = {"data": {"audio": {"duration_seconds": 12.0}}}
        runner.results["separation"] = {
            "data": {"stem_paths": {"guitar": str(self.audio)}}
        }
        runner.stage(
            "guitar_fx", (), "guitar_fx", [], lambda work: runner.fx(work, "guitar")
        )
        record = runner.results["guitar_fx"]
        self.assertEqual(record["status"], "complete")
        self.assertEqual(record["data"]["windows"][0]["status"], "unconfirmed")
        self.assertNotIn("report", record["data"]["windows"][0])

    def test_optional_guitar_tone_only_runs_with_a_library(self):
        runner = self.runner()
        for library, enabled, expected in (
            (None, True, False),
            ({"path": "/probe.json"}, True, True),
            ({"path": "/probe.json"}, False, False),
        ):
            self.config.update(
                guitar_probe_library=library, guitar_tone_enabled=enabled
            )
            with patch.object(runner, "stage") as stage:
                runner.run()
            self.assertEqual(
                any(call.args[0] == "guitar_tone" for call in stage.call_args_list),
                expected,
            )

    def test_bundle_resume_freezes_only_used_synth_checkpoint(self):
        recording = self.root / "recording.json"
        recording.write_text("{}")
        bundle = self.root / "stems.json"
        bundle.write_text(json.dumps({"stems": {"bass": {}, "piano": {}, "other": {}}}))
        weight = self.root / "models/transcription/other_v1_5.pth"
        weight.parent.mkdir(parents=True)
        run = self.root / "run"
        cli = [
            "song_agent.py", "run", str(self.audio), str(run),
            "--artist-song", "test-song", "--title", "Test", "--kind", "live",
            "--version", "test", "--assets-root", str(self.root),
            "--recording-bundle", str(recording), "--stem-bundle", str(bundle),
        ]
        with (
            patch.object(agent.Pipeline, "run", return_value={"sample": {"status": "complete"}}),
            patch.object(agent, "claims", return_value={}),
            patch.object(agent, "draft", return_value=run / "draft.md"),
            redirect_stdout(StringIO()),
            redirect_stderr(StringIO()),
        ):
            with patch.object(sys, "argv", cli):
                self.assertEqual(agent.main(), 0)
            path = run / "run.json"
            self.assertIsNone(agent.read(path)["tsumugi_synth_checkpoint"])
            snapshot = path.read_bytes()
            weight.write_bytes(b"installed")
            with patch.object(sys, "argv", cli + ["--resume"]):
                self.assertEqual(agent.main(), 0)
            self.assertEqual(path.read_bytes(), snapshot)

            # An earlier release pinned a checkpoint even for a non-synth bundle.
            old = agent.read(path)
            old["tsumugi_synth_checkpoint"] = agent.file_record(weight)
            path.write_text(json.dumps(old))
            snapshot = path.read_bytes()
            weight.write_bytes(b"changed")
            with patch.object(sys, "argv", cli + ["--resume"]):
                self.assertEqual(agent.main(), 0)
            weight.unlink()
            with patch.object(sys, "argv", cli + ["--resume"]):
                self.assertEqual(agent.main(), 0)
            self.assertEqual(path.read_bytes(), snapshot)

            # The actual bundle, rather than configured targets, selects the model.
            bundle.write_text(json.dumps({"stems": {"synth-pad-2": {}}}))
            weight.write_bytes(b"installed")
            synth_run = self.root / "synth-run"
            synth_cli = [*cli[:3], str(synth_run), *cli[4:]]
            synth_cli.extend(["--targets", "piano"])
            with patch.object(sys, "argv", synth_cli):
                self.assertEqual(agent.main(), 0)
            self.assertEqual(
                agent.read(synth_run / "run.json")["tsumugi_synth_checkpoint"],
                agent.file_record(weight),
            )
            with patch.object(sys, "argv", synth_cli + ["--resume"]):
                self.assertEqual(agent.main(), 0)
            weight.write_bytes(b"changed")
            with (
                patch.object(sys, "argv", synth_cli + ["--resume"]),
                self.assertRaises(SystemExit) as failure,
            ):
                agent.main()
            self.assertEqual(failure.exception.code, 1)

    def test_old_run_can_resume_with_explicit_guitar_tone_opt_out(self):
        run = self.root / "run"
        cli = [
            "song_agent.py",
            "run",
            str(self.audio),
            str(run),
            "--artist-song",
            "test-song",
            "--title",
            "Test",
            "--kind",
            "studio",
            "--version",
            "test",
            "--assets-root",
            str(self.root),
        ]
        with (
            patch.object(
                agent.Pipeline, "run", return_value={"sample": {"status": "complete"}}
            ),
            patch.object(agent, "claims", return_value={}),
            patch.object(agent, "draft", return_value=run / "draft.md"),
            redirect_stdout(StringIO()),
        ):
            with patch.object(sys, "argv", cli):
                self.assertEqual(agent.main(), 0)
            path = run / "run.json"
            legacy = agent.read(path)
            for key in (
                "guitar_tone_enabled",
                "guitar_probe_library",
                "guitar_probe_files",
                "synth_pitch",
                "vocal_tune_calibration",
                "tsumugi_synth_checkpoint",
            ):
                legacy.pop(key)
            synth_checkpoint = self.root / "models/transcription/other_v1_5.pth"
            synth_checkpoint.parent.mkdir(parents=True)
            synth_checkpoint.write_bytes(b"new synth model")
            path.write_text(json.dumps(legacy))
            snapshot = path.read_bytes()
            for options in ([], ["--no-guitar-tone"]):
                with patch.object(sys, "argv", cli + ["--resume", *options]):
                    self.assertEqual(agent.main(), 0)
                self.assertEqual(path.read_bytes(), snapshot)

    def test_new_vocal_calibration_requires_schema_specific_flag(self):
        run = self.root / "run"
        cli = [
            "song_agent.py", "run", str(self.audio), str(run),
            "--artist-song", "test-song", "--title", "Test", "--kind", "studio",
            "--version", "test", "--assets-root", str(self.root),
        ]
        calibration = self.root / "calibration.json"
        for schema, flag, error_text in (
            (4, "--vocal-calibration", "--vocal-tune-calibration"),
            (3, "--vocal-tune-calibration", "schema-4"),
            (2, "--vocal-calibration", "schema 3"),
        ):
            calibration.write_text(json.dumps({"schema": schema}))
            stderr = StringIO()
            with (
                patch.object(sys, "argv", cli + [flag, str(calibration)]),
                patch.object(agent.Pipeline, "run") as pipeline,
                redirect_stderr(stderr),
                self.assertRaises(SystemExit) as failure,
            ):
                agent.main()
            self.assertEqual(failure.exception.code, 1)
            self.assertIn(error_text, stderr.getvalue())
            self.assertFalse(run.exists())
            pipeline.assert_not_called()

        for schema, flag in ((3, "--vocal-calibration"), (4, "--vocal-tune-calibration")):
            calibration.write_text(json.dumps({"schema": schema}))
            cli[3] = str(self.root / f"run-schema{schema}")
            with (
                patch.object(sys, "argv", cli + [flag, str(calibration)]),
                patch.object(agent.Pipeline, "run", return_value={}),
                patch.object(agent, "draft", return_value=run / "draft.md"),
                redirect_stdout(StringIO()),
            ):
                self.assertEqual(agent.main(), 0)
        # Preserve the immutable options of a previously admitted schema-4 run.
        legacy_run = Path(cli[3])
        config = agent.read(legacy_run / "run.json")
        config["vocal_calibration"] = config.pop("vocal_tune_calibration")
        (legacy_run / "run.json").write_text(json.dumps(config))
        snapshot = (legacy_run / "run.json").read_bytes()
        with (
            patch.object(
                sys, "argv", cli + ["--resume", "--vocal-calibration", str(calibration)]
            ),
            patch.object(agent.Pipeline, "run", return_value={}),
            patch.object(agent, "draft", return_value=run / "draft.md"),
            redirect_stdout(StringIO()),
        ):
            self.assertEqual(agent.main(), 0)
        self.assertEqual((legacy_run / "run.json").read_bytes(), snapshot)

    def test_round2_eval_rejects_missing_replay_before_creating_output(self):
        out = self.root / "eval"
        cli = [
            "song_agent_round2_eval.py", "--round-root", str(self.root),
            "--assets-root", str(self.root), "--output", str(out),
            "--groups", "sections", "refined",
        ]
        with (
            patch.object(sys, "argv", cli),
            patch.object(round2, "sections", return_value={"id": "early"}) as sections,
            redirect_stderr(StringIO()),
            self.assertRaises(SystemExit) as failure,
        ):
            round2.main()
        self.assertEqual(failure.exception.code, 2)
        self.assertFalse(out.exists())
        sections.assert_not_called()
        cli[cli.index("--groups") + 1:] = ["refined", "--replay-run", str(self.root)]
        with (
            patch.object(sys, "argv", cli),
            patch.object(round2, "replay_saved", return_value=[{"id": "replay"}]),
            redirect_stdout(StringIO()),
        ):
            round2.main()
        self.assertEqual(agent.read(out / "summary.json"), {"items": [{"id": "replay"}]})

    def test_fallback_grid_is_not_a_musical_tempo_candidate(self):
        runner = self.runner()
        runner.stage(
            "recording",
            (),
            "timeline",
            [],
            lambda work: (
                {
                    "recording_id": self.config["audio"]["sha256"],
                    "source": {"trim_offset_seconds": 0, "trim_end_seconds": 2.0},
                    "audio": {"duration_seconds": 2.0},
                    "timeline": {
                        "tempo": 120.0,
                        "tempo_source": "fallback",
                        "tempo_candidates": [],
                    },
                },
                [],
                None,
            ),
        )
        evidence = agent.claims(runner.results)
        values = next(iter(evidence.values()))["values"]
        self.assertIsNone(values["tempo_candidate"])
        self.assertEqual(values["tempo_source"], "fallback")
        note = agent.note(self.config, evidence, list(evidence))
        self.assertIn("Musical tempo: unconfirmed; fallback grid only: 120.0 BPM", note)
        self.assertNotIn("Tempo candidate", note)

    def test_live_clock_routes_new_recordings_but_preserves_saved_refinement(self):
        self.config.update(bpm=None, source_url=None, start=None, end=None)
        receipt = self.root / "inspect.json"
        data = {
            "recording_id": self.config["audio"]["sha256"],
            "source": {"version": self.config["version"], "url": None},
            "audio_path": str(self.audio),
        }
        agent.save(receipt, data)
        # Fresh recording commands are the only place where the recording kind
        # selects the new automatic route.
        for kind in ("studio", "live"):
            self.config["kind"] = kind
            runner = self.runner()
            work = self.root / kind
            work.mkdir()
            with patch.object(runner, "command", return_value=receipt) as cmd:
                runner.recording(work)
                args = cmd.call_args_list[0].args[2]
            if kind == "live":
                self.assertEqual(args[-2:], ["--live-grid", "auto"])
            else:
                self.assertNotIn("--live-grid", args)

        # Existing v1 live bundles can have the predecessor onset or fallback
        # clocks. The refined section stage must NOT auto-select a new tracker.
        for source, route in (
            ("onset", None),
            ("fallback", None),
            ("live-onset", "onset"),
            ("beat-this", "beat-this"),
        ):
            timeline = {
                "tempo_source": source, "tempo": 79.0,
                "beats_per_bar": 4, "steps_per_beat": 4,
                "first_downbeat": {"method": "candidate", "seconds": 0.0},
                "bars": [], "sections": [], "section_basis": "test",
                "section_evidence_sha256": "a" * 64,
            }
            recording = data | {
                "title": "Test", "timeline": timeline, "timeline_revision": "b" * 64,
                "audio": {"sha256": "a" * 64}, "source": {
                    "gain_db": -4, "identity_basis": "original-sha256",
                    "trim_offset_seconds": 0, "trim_end_seconds": 5,
                },
            }
            receipt = self.root / (source + "-inspect.json")
            agent.save(receipt, recording)
            runner = self.runner()
            runner.results["recording"] = {"data": recording}
            runner.results["dsp"] = {"data": {"manifest_path": str(self.root / "dsp.json")}}
            work = self.root / ("refine-" + source)
            work.mkdir()
            with patch.object(runner, "command", return_value=receipt) as cmd:
                runner.refined_sections(work)
                args = cmd.call_args_list[0].args[2]
            if route is None:
                self.assertNotIn("--live-grid", args)
            else:
                self.assertEqual(args[-2:], ["--live-grid", route])

    def test_new_live_grid_is_a_tempo_candidate(self):
        for source in ("live-onset", "beat-this"):
            output = self.root / source
            output.mkdir()
            runner = agent.Pipeline(output, self.config, None)
            runner.stage(
                "recording", (), "timeline", [],
                lambda work: (
                    {
                        "recording_id": self.config["audio"]["sha256"],
                        "source": {"trim_offset_seconds": 0, "trim_end_seconds": 2.0},
                        "audio": {"duration_seconds": 2.0},
                        "timeline": {"tempo": 79.0, "tempo_source": source},
                    },
                    [],
                    None,
                ),
            )
            values = next(iter(agent.claims(runner.results).values()))["values"]
            self.assertEqual(values["tempo_candidate"], 79.0)
            self.assertEqual(values["tempo_source"], source)

    def test_v1_grid_without_tempo_provenance_is_unconfirmed_on_resume(self):
        def action(work):
            return (
                {
                    "recording_id": self.config["audio"]["sha256"],
                    "source": {"trim_offset_seconds": 0, "trim_end_seconds": 2.0},
                    "audio": {"duration_seconds": 2.0},
                    "timeline": {"tempo": 120.0, "tempo_candidates": []},
                },
                [],
                None,
            )

        first = self.runner()
        first.stage("recording", (), "timeline", [], action)
        agent.save(self.root / "run.json", self.config)
        first_evidence = agent.claims(first.results)
        initial = agent.draft(self.root, self.config, first_evidence, None, None)

        resumed = self.runner()
        resumed.stage(
            "recording",
            (),
            "timeline",
            [],
            lambda work: self.fail("Recording must be reused"),
        )
        evidence = agent.claims(resumed.results)
        self.assertEqual(evidence, first_evidence)
        values = next(iter(evidence.values()))["values"]
        self.assertIsNone(values["tempo_candidate"])
        self.assertIsNone(values["tempo_source"])
        self.assertEqual(values["grid_tempo"], 120.0)
        draft = agent.draft(self.root, self.config, evidence, None, None)
        self.assertNotEqual(draft, initial)
        for path in (initial, draft):
            note = path.read_text()
            self.assertIn(
                "Musical tempo: unconfirmed; grid only: 120.0 BPM (unknown provenance)",
                note,
            )
            self.assertNotIn("Tempo candidate", note)
            self.assertNotIn("fallback grid", note)

    def test_malformed_successful_key_report_fails_and_retries(self):
        def run_key(data):
            runner = self.runner()
            runner.results["recording"] = {
                "data": {
                    "audio_path": str(self.audio),
                    "audio": {"sha256": agent.digest(self.audio)},
                }
            }

            def command(work, component, args):
                path = work / "001.stdout"
                agent.save(path, data)
                return path

            with patch.object(runner, "command", side_effect=command):
                runner.stage("key", (), "song_key", [], runner.key)
            return runner.results["key"]

        malformed = run_key({"model_sha256": "a" * 64})
        self.assertEqual(malformed["status"], "failed")
        evidence = agent.claims({"key": malformed})
        self.assertIn(
            "Unconfirmed: Malformed key report",
            agent.note(self.config, evidence, list(evidence)),
        )
        healthy = run_key(self.key_report(None))
        self.assertEqual(healthy["status"], "complete")
        self.assertNotEqual(healthy["id"], malformed["id"])

    def test_missing_checkpoint_does_not_block_independent_key(self):
        self.config["checkpoint"] = None
        runner = self.runner()
        runner.results["recording"] = {
            "data": {
                "manifest_path": "/recording/manifest.json",
                "audio_path": str(self.audio),
                "audio": {"sha256": agent.digest(self.audio)},
            }
        }
        runner.results["separation"] = {
            "data": {
                "stems": {"vocals": {}},
                "stem_paths": {"vocals": str(self.audio)},
                "manifest_path": "/stems/manifest.json",
            }
        }
        with patch.object(runner, "command") as command:
            runner.stage(
                "notes",
                (),
                "basic-pitch",
                [],
                lambda work: runner.transcribe(work, "basic-pitch"),
            )
            runner.stage("arrangement", (), "band-live", [], runner.arrangement)
            command.assert_not_called()
        for name in ("notes", "arrangement"):
            self.assertEqual(runner.results[name]["status"], "unconfirmed")
            self.assertIn("checkpoint not installed", runner.results[name]["reason"])
        report = self.root / "key-report.json"
        agent.save(report, self.key_report(None))
        with patch.object(runner, "command", return_value=report):
            runner.stage("key", (), "song_key", [], runner.key)
        self.assertEqual(runner.results["key"]["status"], "complete")

    def test_arrangement_parity_normalizes_only_run_paths(self):
        def source(run_id):
            folder = self.root / run_id
            folder.mkdir()
            (folder / "mix.flac").write_bytes(b"mix")
            (folder / "bass.mid").write_bytes(b"notes")
            document = folder / "source.json"
            agent.save(
                document,
                {
                    "mix_path": f"../{run_id}/mix.flac",
                    "tracks": [{"midi_path": f"../{run_id}/bass.mid", "role": "bass"}],
                },
            )
            return document

        left, right = source("integrated"), source("direct")
        self.assertNotEqual(agent.read(left), agent.read(right))
        self.assertEqual(normalized_source(left), normalized_source(right))
        (right.parent / "bass.mid").write_bytes(b"different notes")
        self.assertNotEqual(normalized_source(left), normalized_source(right))

    def test_unmerged_capabilities_do_not_run_baseline_or_snapshot_tools(self):
        tone = self.root / "tone"
        matcher = tone / "minifreak_lab/matcher.py"
        matcher.parent.mkdir(parents=True)
        matcher.write_text("# Baseline matcher, no shared ranking interface")
        runner = self.runner()
        runner.results["recording"] = {
            "data": {"manifest_path": "/recording/manifest.json"}
        }
        with (
            patch.object(agent, "TONE", tone),
            patch.object(runner, "command") as command,
        ):
            with self.assertRaisesRegex(agent.Unavailable, "Guitar FX"):
                runner.fx(self.root, "guitar")
            with self.assertRaisesRegex(
                agent.Unavailable, "Synth tone ranking interface"
            ):
                runner.synth(self.root)
            command.assert_not_called()

    def test_live_profile_uses_component_cli(self):
        self.config.update(
            separation_model=agent.LIVE_MODEL, targets=agent.LIVE_TARGETS
        )
        runner = self.runner()
        runner.results["recording"] = {
            "data": {"manifest_path": "/recording/manifest.json"}
        }
        with (
            patch.object(
                runner, "command", side_effect=RuntimeError("stop")
            ) as command,
            self.assertRaisesRegex(RuntimeError, "stop"),
        ):
            runner.separation(self.root)
        self.assertEqual(
            command.call_args.args[2],
            [
                "-m",
                "stem_analysis",
                "separate",
                "/recording/manifest.json",
                str(self.root / "bundle"),
                "--model",
                agent.LIVE_MODEL,
                "--targets",
                *agent.LIVE_TARGETS,
            ],
        )
        self.assertTrue(command.call_args.kwargs["heavy"])

    def test_synth_opt_in_matches_component_aliases_and_leaves_other_stems(self):
        runner = self.runner()
        self.assertEqual(runner.synth_pitch_args(["synth"]), [])
        for option in ("combined", "ranker"):
            self.config["synth_pitch"] = option
            self.assertEqual(
                runner.synth_pitch_args(["synth-lead-2", "piano"]),
                [f"--synth-pitch-{option}"],
            )
            self.assertEqual(runner.synth_pitch_args(["piano", "keys", "other"]), [])

    def test_guitar_tone_projects_each_named_part_and_retries_failure(self):
        probe = self.root / "dry.wav"
        probe.write_bytes(b"independent dry")
        library = self.root / "library.json"
        library.write_text(json.dumps([{"path": probe.name}]))
        self.config.update(
            guitar_probe_library=agent.file_record(library),
            guitar_probe_files=agent.probe_files(library),
        )
        parts = ["lead-guitar", "rhythm-guitar-2", "bass-guitar"]
        stems = {}
        for name in parts:
            path = self.root / f"{name}.wav"
            path.write_bytes(name.encode())
            stems[name] = agent.file_record(path)
        runner = self.runner()
        runner.results = {
            "recording": {"data": {"audio": {"duration_seconds": 8.0}}},
            "separation": {
                "data": {
                    "stem_paths": {n: row["path"] for n, row in stems.items()},
                    "stems": stems,
                    "layer_evidence": {
                        "layers": [
                            {
                                "layer_id": "lead-guitar",
                                "regions": [
                                    {
                                        "start_seconds": 0,
                                        "end_seconds": 4,
                                        "rms_dbfs": -40,
                                    },
                                    {
                                        "start_seconds": 4,
                                        "end_seconds": 8,
                                        "rms_dbfs": -10,
                                    },
                                ],
                            },
                        ]
                    },
                }
            },
        }

        def command(work, component, args):
            target = Path(args[3])
            if target.name == "part-001":
                raise RuntimeError("Tone unavailable")
            target.mkdir()
            report = {
                "source_sha256": stems["lead-guitar"]["sha256"],
                "di_sha256": agent.digest(probe),
                "start_s": 4.0,
                "duration_s": 4.0,
                "qc": {"blocks": [{"name": "candidate"}]},
                "model_sha256": None,
                "status": "pending_user_listening",
                "probe_mode": "library_di",
                "probe_independence": "unverified",
                "di": str(probe),
                "initial_loss": 0.5,
                "matched_reload_loss": 0.3,
                "renderer_binary_sha256": "a" * 64,
            }
            agent.save(target / "match.json", report)
            return target / "match.json"

        with patch.object(runner, "command", side_effect=command) as mock:
            runner.stage("guitar_tone", (), "guitar_tone_match", [], runner.guitar_tone)
        record = runner.results["guitar_tone"]
        self.assertEqual(mock.call_count, 2)
        self.assertEqual(record["status"], "partial")
        self.assertEqual([p["stem"] for p in record["data"]["parts"]], parts[:2])
        evidence = agent.claims({"guitar_tone": record})
        rendered = agent.note(self.config, evidence, list(evidence))
        self.assertIn("QC block candidates", rendered)
        self.assertIn("Tone unavailable", rendered)
        self.assertNotIn("bass-guitar", rendered)
        receipt = self.root / record["id"] / "evidence.json"
        agent.load_evidence(receipt, self.config)
        record["data"]["parts"][0]["report"]["qc"] = {"blocks": [{"name": "invented"}]}
        receipt.write_text(json.dumps(record))
        receipt.with_suffix(".sha256").write_text(agent.digest(receipt))
        with self.assertRaisesRegex(ValueError, "disagrees with verified renderer"):
            agent.load_evidence(receipt, self.config)

    def test_preserved_result_and_provenance(self):
        calls = []

        def action(work):
            artifact = work / "artifact.json"
            agent.save(artifact, {"count": 42})
            calls.append(work)
            return {"count": 42}, [artifact], "model-hash"

        first = self.runner()
        first.stage("measurement", (), "test-cli", ["not listening verified"], action)
        second = self.runner()
        second.stage("measurement", (), "test-cli", [], action)
        self.assertEqual(first.results, second.results)
        self.assertEqual(len(calls), 1)
        record = second.results["measurement"]
        self.assertEqual(record["model_hash"], "model-hash")
        self.assertEqual(record["source_time_range"]["start"], 2.0)
        self.assertEqual(record["source_time_range"]["end"], 6.0)
        self.assertEqual(record["data"], {"count": 42})
        self.assertEqual(record["human_listening"], "not_verified")
        self.assertIsNone(record["confidence"])
        self.assertEqual(record["source_sha256"], self.config["audio"]["sha256"])
        self.assertEqual(len(record["git_commit"]), 40)
        with self.assertRaises(FileExistsError):
            agent.save(calls[0] / "evidence.json", {"replacement": True})
        self.assertEqual(agent.read(calls[0] / "evidence.json"), record)
        (calls[0] / "artifact.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Saved evidence changed"):
            self.runner().stage("measurement", (), "test-cli", [], action)

    def test_unavailable_then_resume_with_dependency(self):
        def unavailable(work):
            raise agent.Unavailable("not available on this checkout")

        def available(work):
            return {"value": 3}, [], None

        first = self.runner()
        first.stage("upstream", (), "measurement", [], unavailable)
        first.stage("downstream", ("upstream",), "consumer", [], available)
        self.assertEqual(first.results["upstream"]["status"], "unconfirmed")
        self.assertEqual(first.results["downstream"]["status"], "unconfirmed")
        first_files = list(self.root.glob("*/*/evidence.json"))
        before = {path: path.read_bytes() for path in first_files}
        second = self.runner()
        second.stage("upstream", (), "measurement", [], available)
        second.stage("downstream", ("upstream",), "consumer", [], available)
        self.assertEqual(second.results["downstream"]["status"], "complete")
        self.assertEqual(second.results["upstream"]["data"], {"value": 3})
        self.assertEqual(
            second.results["downstream"]["dependencies"],
            [second.results["upstream"]["id"]],
        )
        self.assertEqual(before, {path: path.read_bytes() for path in first_files})

    def test_evidence_synthesis_order_only(self):
        runner = self.runner()
        runner.stage(
            "known",
            (),
            "detector",
            ["candidate"],
            lambda work: (
                {"pitch": 65, "fx": None},
                [],
                "digest",
            ),
        )
        runner.stage(
            "missing",
            ("known",),
            "unavailable",
            [],
            lambda work: (
                {},
                [],
                None,
            ),
        )
        evidence = agent.claims(runner.results)
        order = list(reversed(evidence))
        draft = agent.note(self.config, evidence, order)
        self.assertIn('"pitch": 65', draft)
        self.assertIn('"fx": null', draft)
        self.assertIn("Null means unconfirmed", draft)
        self.assertLess(draft.index("### Missing"), draft.index("### Known"))
        for selection in (
            {"evidence_order": order, "pitch": 72},
            {"evidence_order": [order[0], order[0]]},
            {"evidence_order": ["unknown-id", order[1]]},
            {"evidence_order": [order[0]]},
            {"evidence_order": [None, order[1]]},
        ):
            with self.assertRaises(ValueError):
                agent.validate_order(selection, evidence)
        with patch.object(
            agent,
            "local_synthesis",
            return_value={"evidence_order": order, "pitch": 100},
        ):
            path = agent.draft(
                self.root, self.config, evidence, "http://localhost", "model"
            )
        self.assertIn('"pitch": 65', path.read_text())
        self.assertNotIn('"pitch": 100', path.read_text())
        self.assertIn("local_error", agent.read(path.parent / "synthesis.json"))

    def test_shared_lock_never_removes_another_owner(self):
        (self.root / "sep.reserved").write_text("another worker")
        with self.assertRaises(agent.Unavailable), agent.model_lock(self.root):
            self.fail("Should not acquire a reservation")
        (self.root / "sep.reserved").unlink()
        lock = self.root / "sep.lock"
        lock.mkdir()
        (lock / "owner").write_text("another worker")
        with self.assertRaises(agent.Unavailable), agent.model_lock(self.root):
            self.fail("Should not acquire another worker's lock")
        self.assertEqual((lock / "owner").read_text(), "another worker")
        (lock / "owner").unlink()
        lock.rmdir()
        with self.assertRaises(RuntimeError), agent.model_lock(self.root):
            self.assertIn(str(os.getpid()), (lock / "owner").read_text())
            raise RuntimeError("job failed")
        self.assertFalse(lock.exists())

    def test_local_endpoint_refuses_public_host(self):
        for endpoint in (
            "https://api.openai.com/v1/chat/completions",
            "https://8.8.8.8/",
        ):
            with self.assertRaises(ValueError):
                agent.local_synthesis(endpoint, "example", "test")

    def test_local_openai_compatible_endpoint(self):
        received = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                received.append(
                    json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                )
                payload = json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": '{"evidence_order":["recording/1"]}',
                                }
                            }
                        ]
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                result = agent.local_synthesis(
                    f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                    "test-mlx",
                    "measured evidence only",
                )
            finally:
                server.shutdown()
                worker.join()
        self.assertEqual(result, {"evidence_order": ["recording/1"]})
        self.assertEqual(received[0]["model"], "test-mlx")
        self.assertEqual(
            received[0]["messages"][0]["content"], "measured evidence only"
        )

    def test_no_overwrite_publish(self):
        path = self.root / "evidence.json"
        agent.save(path, {"x": 1})
        with self.assertRaises(FileExistsError):
            agent.save(path, {"x": 2})
        self.assertEqual(json.loads(path.read_text()), {"x": 1})

    def test_calling_agent_cannot_modify_claim_snapshot(self):
        runner = self.runner()

        def action(work):
            report = work / "key.json"
            data = self.key_report("A minor")
            agent.save(report, data)
            return data, [report], data["model_sha256"]

        runner.stage(
            "key",
            (),
            "key-estimator",
            [],
            action,
        )
        agent.save(self.root / "run.json", self.config)
        evidence = agent.claims(runner.results)
        path = agent.draft(self.root, self.config, evidence, None, None)
        order_path = self.root / "order.json"
        agent.save(order_path, {"evidence_order": list(evidence)})
        self.assertIn("Global key candidate: A minor", path.read_text())
        argv = ["song_agent.py", "synthesize", str(path.parent), str(order_path)]
        with patch.object(sys, "argv", argv), redirect_stdout(StringIO()):
            self.assertEqual(agent.main(), 0)
        original = list(path.parent.glob("agent-*.md"))
        self.assertEqual(len(original), 1)
        self.assertIn("Global key candidate: A minor", original[0].read_text())

        value = next(iter(evidence.values()))
        value["values"]["key_candidate"] = "E major"
        (path.parent / "claims.json").write_text(json.dumps(evidence))
        with (
            patch.object(sys, "argv", argv),
            redirect_stderr(StringIO()),
            self.assertRaises(SystemExit) as failure,
        ):
            agent.main()
        self.assertEqual(failure.exception.code, 1)
        self.assertEqual(list(path.parent.glob("agent-*.md")), original)

    def test_arrangement_uses_model_assisted_studio_path_and_checks_identity(self):
        checkpoint = self.root / "model.onnx"
        checkpoint.write_bytes(b"model")
        self.config["checkpoint"] = agent.file_record(checkpoint)
        runner = self.runner()
        runner.results = {
            "recording": {
                "data": {
                    "manifest_path": "/recording/manifest.json",
                    "recording_id": "recording-id",
                    "timeline_revision": "revision-id",
                    "audio": {"sha256": "audio-id"},
                }
            },
            "separation": {
                "data": {
                    "stem_paths": {"guitar": "/stem/guitar.flac"},
                    "manifest_path": "/stem/manifest.json",
                }
            },
        }
        work = self.root / "attempt"
        variant = work / "library/session/variant"
        variant.mkdir(parents=True)
        source = variant / "source.json"
        source_data = {
            "recording_id": "recording-id",
            "timeline_revision": "revision-id",
            "mix_sha256": "audio-id",
            "requested_backend": "auto",
            "note_model_status": "ready",
            "tracks": [{"name": "guitar", "guitar_from_mix": True}],
            "phrases": [
                {
                    "instrument": "guitar",
                    "bar": 2,
                    "guitar_technique_evidence": [{"kind": "palm_mute", "step": 1}],
                }
            ],
        }
        agent.save(source, source_data)
        agent.save(
            variant / "review.json",
            {
                "allocation": {
                    "status": "candidate",
                    "non_band_coverage": {"method": "cover"},
                },
                "decisions": [],
                "practice_tracks": [],
            },
        )
        receipt = work / "receipt.json"
        agent.save(receipt, {"source": str(source), "arrangement": str(variant)})
        with patch.object(runner, "command", return_value=receipt) as command:
            data, artifacts, model_hash = runner.arrangement(work)
        self.assertEqual(
            command.call_args.args[2],
            [
                "-m",
                "studio",
                "run",
                "/recording/manifest.json",
                str(work / "library"),
                "--backend",
                "auto",
                "--profile",
                "band-live",
                "--stem-bundle",
                "/stem/manifest.json",
            ],
        )
        self.assertTrue(data["non_band_coverage_available"])
        self.assertEqual(data["separated_guitar_decoder_parts"], ["guitar"])
        self.assertEqual(
            data["guitar_technique_candidates"],
            [
                {
                    "instrument": "guitar",
                    "bar": 2,
                    "marks": [{"kind": "palm_mute", "step": 1}],
                }
            ],
        )
        self.assertEqual(model_hash, agent.digest(checkpoint))
        self.assertIn(source, artifacts)
        projected = agent.claim_lines(
            "arrangement",
            data
            | {
                "non_band_coverage": "candidate",
                "source_decisions": {
                    "guitar": {"decisions": {"assigned": 1}, "assignments": []},
                    "bass": {"decisions": {"assigned": 2}, "assignments": []},
                },
            },
        )
        self.assertTrue(any("guitar: " in line for line in projected))
        self.assertTrue(any("bass: " in line for line in projected))
        self.assertTrue(any("palm_mute" in line for line in projected))
        self.assertTrue(any("decoder parts: guitar" in line for line in projected))
        runner.results["separation"]["data"]["stem_paths"]["synth-pad"] = "/stem/synth.flac"
        synth_checkpoint = self.root / "other_v1_5.pth"
        synth_checkpoint.write_bytes(b"tsumugi")
        runner.config["tsumugi_synth_checkpoint"] = agent.file_record(synth_checkpoint)
        synth = {
            "name": "synth-pad",
            "path": "audio/stem-synth-pad.flac",
            "transcription_backend": "tsumugi_and_spectrum",
        }
        source_data["tracks"].append(synth)
        source.write_text(json.dumps(source_data))
        (variant / "audio").mkdir()
        agent.save(
            variant / "audio/synth-pad-tsumugi.json",
            {"identity": {"model_sha256": agent.digest(synth_checkpoint)}},
        )
        with patch.object(runner, "command", return_value=receipt) as command:
            data, _, model_hash = runner.arrangement(work)
        self.assertTrue(command.call_args.kwargs["heavy"])
        self.assertEqual(data["tsumugi_synth_models"], {"synth-pad": agent.digest(synth_checkpoint)})
        self.assertEqual(model_hash, agent.digest(checkpoint))
        runner.config.pop("tsumugi_synth_checkpoint")
        synth["transcription_backend"] = "basic_pitch_onnx_and_spectrum"
        source.write_text(json.dumps(source_data))
        with patch.object(runner, "command", return_value=receipt) as command:
            data, _, _ = runner.arrangement(work)
        self.assertIn("--no-tsumugi-synth", command.call_args.args[2])
        self.assertFalse(command.call_args.kwargs["heavy"])
        self.assertNotIn("tsumugi_synth_models", data)
        source_data["timeline_revision"] = "wrong-revision"
        source.write_text(json.dumps(source_data))
        with (
            patch.object(runner, "command", return_value=receipt),
            self.assertRaises(ValueError),
        ):
            runner.arrangement(work)

    def test_harmony_reuses_dsp_provenance_not_current_key_weights(self):
        runner = self.runner()
        dsp = self.root / "dsp"
        dsp.mkdir()
        agent.save(
            dsp / "source.json",
            {
                "key_candidate": "A minor",
                "ensemble_chord_candidates": [{"symbol": "Am"}],
            },
        )
        runner.results["dsp"] = {
            "git_commit": "original-dsp-commit",
            "data": {"manifest_path": str(dsp / "manifest.json")},
        }
        current = self.root / "current"
        (current / "acoustic").mkdir(parents=True)
        (current / "acoustic/key_model.py").write_text("# New checkout weights")
        with patch.object(agent, "STUDIO", current):
            data, files, model_hash = runner.harmony(self.root)
        self.assertEqual(data["source_dsp_commit"], "original-dsp-commit")
        self.assertEqual(data["key_candidate"], "A minor")
        self.assertEqual(files, [dsp / "source.json"])
        # Reading prior DSP evidence is not a new inference with current model weights.
        self.assertIsNone(model_hash)


if __name__ == "__main__":
    unittest.main()
