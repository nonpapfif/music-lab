import json
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from collections.abc import Iterator
from contextlib import chdir, contextmanager, redirect_stdout
from io import StringIO
from pathlib import Path
from typing import Any
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import soundfile as sf

from musiccopy import workflow as app


def arrangement(**changes: Any) -> app.Arrangement:
    data = {
        "status": "partial",
        "summary": "Draft",
        "evidence": [],
        "issues": [],
        "part": "guitar",
        "bpm": 102,
        "meter": "4/4",
        "changes": [],
        "patch_notes": [],
        "events": [
            {
                "start_beat": 0,
                "duration_beats": 1,
                "pitches": [40, 47],
                "hand": "single",
                "strings": [6, 5],
                "frets": [0, 2],
            }
        ],
    }
    data.update(changes)
    return app.Arrangement.model_validate(data)


class PipelineTests(unittest.TestCase):
    def test_playable_guitar(self) -> None:
        self.assertEqual(app.score_errors(arrangement()), [])

    def test_fret_limit(self) -> None:
        score = arrangement()
        score.events[0].frets = [22, 2]
        self.assertTrue(any("21 frets" in x for x in app.score_errors(score)))

    def test_span_three_is_rejected(self) -> None:
        score = arrangement()
        score.events[0].frets = [1, 4]
        self.assertTrue(any("span" in x for x in app.score_errors(score)))

    def test_same_string_collision(self) -> None:
        score = arrangement()
        score.events[0].strings = [6, 6]
        self.assertTrue(any("same string" in x for x in app.score_errors(score)))

    def test_tab_pitch_mismatch(self) -> None:
        score = arrangement()
        score.events[0].pitches = [41, 47]
        self.assertTrue(any("mismatch" in x for x in app.score_errors(score)))

    def test_bass_range(self) -> None:
        score = arrangement(part="bass")
        score.events[0].pitches = [23]
        score.events[0].strings = [4]
        score.events[0].frets = [0]
        self.assertTrue(any("E1" in x for x in app.score_errors(score)))

    def test_keyboard_hand_span(self) -> None:
        score = arrangement(part="keyboard")
        score.events[0].hand = "right"
        score.events[0].pitches = [60, 76]
        self.assertTrue(any("span" in x for x in app.score_errors(score)))

    def test_overlapping_hand(self) -> None:
        score = arrangement(part="keyboard")
        score.events[0].hand = "right"
        score.events.append(score.events[0].model_copy())
        self.assertTrue(any("Overlapping" in x for x in app.score_errors(score)))

    def test_low_note_octave_substitution_and_keyboard_bass_role(self) -> None:
        from musiccopy.local_arrangement import reduce_notes

        def note(pitch: int) -> dict[str, int | float]:
            return {"pitch": pitch, "start_seconds": 0.012, "end_seconds": 0.283}

        guitar, changes = reduce_notes("guitar", [note(38)], [], 120, 1)
        self.assertEqual(guitar[0]["pitches"], [50])
        self.assertIn("Recording tuning unverified", changes[0])
        self.assertEqual(guitar[0]["start_beat"] % (1 / 16), 0)
        keyboard, changes = reduce_notes(
            "keyboard",
            [note(pitch) for pitch in [48, 55, 58]],
            [note(36)],
            120,
            1,
        )
        self.assertEqual([event["pitches"][0] for event in keyboard], [58, 55])
        self.assertTrue(any("MIDI 48" in change for change in changes))

    def test_evidence_checks_part_hand_and_timing(self) -> None:
        score = arrangement()
        self.assertTrue(app.score_errors(score, "keyboard"))
        score.events[0].hand = "left"
        self.assertTrue(any("hand" in error for error in app.score_errors(score)))
        score.events[0].hand = "single"
        notes = [{"pitch": pitch, "start_seconds": 3.0, "end_seconds": 3.2} for pitch in [40, 47]]
        self.assertTrue(app.score_evidence_errors(score, "guitar", notes, 4))
        for note in notes:
            note.update(start_seconds=0.0, end_seconds=60 / score.bpm)
        self.assertEqual(app.score_evidence_errors(score, "guitar", notes, 4), [])

    def test_failed_stage_does_not_block_independent_effects(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            app.write_json(
                run / "request.json", {"song": "Test", "budget_usd": 0, "stages": list(app.STAGES)}
            )
            app.write_json(
                run / "workflow.json", {"stages": {"orchestrator": {"status": "completed"}}}
            )
            with (
                patch.object(app, "source_stage", return_value={"status": "completed"}),
                patch.object(app, "analysis_stage", return_value={"status": "partial"}),
                patch.object(app, "separation_stage", return_value={"status": "partial"}),
                patch.object(app, "score_stage", side_effect=RuntimeError("Score failed")),
                patch.object(app, "effects_stage", return_value={"status": "partial"}) as effects,
            ):
                result = app.execute(run)
            effects.assert_called_once()
            self.assertEqual(result["stages"]["score"]["status"], "failed")
            self.assertEqual(result["status"], "partial")
            self.assertTrue((run / "delivery.zip").is_file())

    def test_default_run_includes_scores_and_effects(self) -> None:
        self.assertEqual(app.DEFAULT_STAGES, app.STAGES)
        self.assertEqual(app.SCORE_PARTS, ("guitar", "keyboard", "bass", "vocals"))

    def test_run_help_omits_paid_options(self) -> None:
        output = StringIO()
        with (
            patch("sys.argv", ["music_copy.py", "run", "--help"]),
            redirect_stdout(output),
            self.assertRaises(SystemExit) as exit_info,
        ):
            app.main()
        self.assertEqual(exit_info.exception.code, 0)
        self.assertNotIn("--allow-paid", output.getvalue())
        self.assertNotIn("--budget", output.getvalue())

    def test_music_copy_has_no_openai_request_path(self) -> None:
        sources = [app.ROOT / "music_copy.py", app.ROOT / "mcopy", app.ROOT / "config.json"]
        sources.extend((app.ROOT / "musiccopy").rglob("*.py"))
        for source in sources:
            with self.subTest(source=source.relative_to(app.ROOT)):
                self.assertNotRegex(
                    source.read_text(), r"api\.openai\.com|\b(from|import) openai\b|OPENAI_API_KEY"
                )

    def test_doctor_reports_only_local_skill_files(self) -> None:
        paths = {
            "separation": "music-copy-orchestrator/references/separation.md",
            "score": "music-score-generation/SKILL.md",
            "orchestrator": "music-copy-orchestrator/SKILL.md",
        }
        with tempfile.TemporaryDirectory() as temp:
            for kind in ("missing", "directory", "file"):
                with self.subTest(kind=kind):
                    for relative in paths.values():
                        path = Path(temp) / ".agents/skills" / relative
                        if kind == "directory":
                            path.mkdir(parents=True)
                        elif kind == "file":
                            path.rmdir()
                            path.touch()
                    output = StringIO()
                    with (
                        patch("sys.argv", ["music_copy.py", "doctor"]),
                        patch.dict(
                            "os.environ",
                            {
                                "MCOPY_ASSETS_ROOT": temp,
                                "MCOPY_CONFIG": str(app.ROOT / "config.json"),
                            },
                        ),
                        redirect_stdout(output),
                    ):
                        app.main()
                    expected = {
                        "root": str(app.ROOT),
                        "skills": {key: kind == "file" for key in paths},
                        "model_environments": {"guitar-bsroformer": False},
                        "transcriber": False,
                    }
                    self.assertEqual(output.getvalue(), json.dumps(expected, indent=2) + "\n")

    def test_run_root_uses_checkout_default_and_preserves_overrides(self) -> None:
        with (
            tempfile.TemporaryDirectory() as temp,
            chdir(temp),
            patch.dict("os.environ", clear=True),
        ):
            caller = Path.cwd()
            app.write_json(caller / "custom.json", {"run_root": "custom-runs"})
            self.assertEqual(app.run_root(), (app.ROOT / "runs/music-copy").resolve())
            with patch.dict("os.environ", {"MCOPY_CONFIG": "custom.json"}):
                self.assertEqual(app.run_root(), caller / "custom-runs")
            with patch.dict(
                "os.environ", {"MCOPY_CONFIG": "custom.json", "MCOPY_RUN_ROOT": "env-runs"}
            ):
                self.assertEqual(app.run_root(), caller / "env-runs")
                self.assertEqual(app.run_root("flag-runs"), caller / "flag-runs")
                with self.assertRaisesRegex(app.Blocked, "Run root parent is unavailable"):
                    app.run_root("missing/runs")

    def source_run(self, temp: str) -> Path:
        original = Path(temp) / "original.wav"
        sf.write(original, 0.2 * np.sin(np.arange(16000) * 0.14), 16000)
        return app.initialize(
            Namespace(
                song="Tone",
                input=str(original),
                url=None,
                start=0.1,
                end=0.9,
                budget=None,
                models=None,
                stages=["source"],
                run_root=temp,
            )
        )

    def test_source_only_no_api_and_missing_artifact_rebuilt(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            run = self.source_run(temp)
            request = app.read_json(run / "request.json")
            self.assertIs(request["paid_authorized"], False)
            self.assertEqual(request["budget_usd"], 0.0)
            ledger = run / "usage.json"
            app.write_json(ledger, {"calls": [{"stage": "source", "status": "uncertain"}]})
            saved_usage = ledger.read_bytes()
            with patch(
                "socket.getaddrinfo", side_effect=AssertionError("Unexpected network")
            ) as dns:
                self.assertEqual(app.execute(run)["status"], "completed")
                source = app.read_json(run / "source.json")
                self.assertEqual(source["sha256"], app.file_hash(Path(source["file"])))
                Path(source["file"]).unlink()
                self.assertEqual(app.execute(run)["status"], "completed")
                dns.assert_not_called()
            self.assertEqual(ledger.read_bytes(), saved_usage)
            with ZipFile(run / "delivery.zip") as archive:
                self.assertEqual(set(archive.namelist()), {"source.json", "delivery-manifest.json"})

    def test_state_read_under_lock_and_validated_before_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            run = self.source_run(temp)
            app.execute(run)
            finished = app.read_json(run / "workflow.json")
            app.write_json(run / "workflow.json", {"stages": {}})

            @contextmanager
            def lock_then_latest_state(_run: Path) -> Iterator[None]:
                app.write_json(run / "workflow.json", finished)
                yield

            with (
                patch.object(app, "run_lock", lock_then_latest_state),
                patch.object(app, "source_stage") as source,
            ):
                app.execute(run)
                source.assert_not_called()

    def saved_run_command(self, action: str, run: Path) -> subprocess.CompletedProcess[str]:
        entry = [sys.executable, str(app.ROOT / "music_copy.py")]
        if action == "worker":
            entry = [sys.executable, "-m", "musiccopy.workflow"]
        return subprocess.run(
            [*entry, action, run.name, "--run-root", str(run.parent)],
            cwd=app.ROOT,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_resume_and_worker_run_locally_with_invalid_or_nonpositive_budgets(self) -> None:
        for action in ("resume", "worker"):
            for budget in (None, "0", "5", "invalid", True, float("nan"), float("-inf")):
                with (
                    self.subTest(action=action, budget=budget),
                    tempfile.TemporaryDirectory() as temp,
                ):
                    run = self.source_run(temp)
                    request = run / "request.json"
                    app.write_json(
                        request,
                        app.read_json(request) | {"paid_authorized": True, "budget_usd": budget},
                    )
                    result = self.saved_run_command(action, run)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stderr, "")
                    self.assertEqual(json.loads(result.stdout)["status"], "completed")
                    self.assertTrue((run / "source/input.flac").is_file())

    def assert_paid_run_unchanged(self, action: str, budget: float, *, locked: bool) -> None:
        with tempfile.TemporaryDirectory() as temp:
            run = self.source_run(temp)
            request_path = run / "request.json"
            request = app.read_json(request_path) | {"paid_authorized": True, "budget_usd": budget}
            app.write_json(request_path, request)
            app.write_json(run / "source.json", {"status": "partial", "artist": "Fixture"})
            app.write_json(run / "usage.json", {"calls": [{"stage": "source"}]})
            app.write_json(run / "responses/source.json", {"status": "completed"})
            app.package(run, {"source.json": app.file_hash(run / "source.json")})
            if locked:
                (run / ".lock").write_text("saved lock")

            def snapshot() -> dict[Path, tuple[int, bytes | None]]:
                return {
                    path.relative_to(run): (
                        path.stat().st_mtime_ns,
                        path.read_bytes() if path.is_file() else None,
                    )
                    for path in (run, *run.rglob("*"))
                }

            before = snapshot()
            state = app.read_json(run / "workflow.json")
            blocked = self.saved_run_command(action, run)
            self.assertEqual(blocked.returncode, 1)
            self.assertEqual(blocked.stdout, "")
            self.assertEqual(
                blocked.stderr,
                "The paid Music Copy stage was removed. Saved files were not changed. "
                "Start a new run with --input or --url.\n",
            )
            self.assertEqual(snapshot(), before)
            status = self.saved_run_command("status", run)
            self.assertEqual(status.returncode, 0)
            self.assertEqual(status.stderr, "")
            self.assertEqual(status.stdout, json.dumps(state, ensure_ascii=False, indent=2) + "\n")
            self.assertEqual(snapshot(), before)

    def test_resume_refuses_paid_request_without_writing(self) -> None:
        for budget in (5, 2.5, float("inf")):
            with self.subTest(budget=budget):
                self.assert_paid_run_unchanged("resume", budget, locked=False)

    def test_worker_refuses_paid_request_without_writing(self) -> None:
        for budget in (5, 2.5, float("inf")):
            with self.subTest(budget=budget):
                self.assert_paid_run_unchanged("worker", budget, locked=True)

    def test_silent_source_and_symbolic_delivery_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            run = self.source_run(temp)
            sf.write(Path(temp) / "original.wav", np.zeros(16000), 16000)
            state = app.execute(run)
            self.assertEqual(state["stages"]["source"]["status"], "failed")
            target = Path(temp) / "old.json"
            target.write_text("{}")
            (run / "analysis.json").symlink_to(target)
            with self.assertRaisesRegex(app.Blocked, "symbolic link"):
                app.package(run, {"analysis.json": app.file_hash(target)})
            with ZipFile(run / "delivery.zip") as archive:
                self.assertEqual(archive.namelist(), ["delivery-manifest.json"])

    def test_stale_score_files_are_not_delivered(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            run = self.source_run(temp)
            app.execute(run)
            request = app.read_json(run / "request.json") | {
                "stages": ["source", "score"],
                "parts": ["guitar", "keyboard"],
                "formats": ["mid"],
            }
            app.write_json(run / "request.json", request)
            stale = run / "scores/guitar/section-0040.json"
            app.write_json(stale, {"stale": True})

            def worker(args: list[str], _log: Path) -> None:
                output = Path(args[args.index("--output") + 1])
                if "transcribe" in args:
                    app.write_json(
                        output,
                        {"notes": [{"pitch": 64, "start_seconds": 0.1, "end_seconds": 0.35}]},
                    )
                else:
                    manifest = app.read_json(output.parent / "score-manifest.json")
                    self.assertEqual(manifest["sections"], ["section-0000.json"])
                    (output.parent / "guide.mid").write_bytes(b"test MIDI fixture")

            with patch.object(app, "command", side_effect=worker):
                state = app.execute(run)
            self.assertEqual(state["stages"]["score"]["status"], "partial")
            with ZipFile(run / "delivery.zip") as archive:
                members = archive.namelist()
                self.assertEqual(sum(name.endswith("guide.mid") for name in members), 2)
                self.assertFalse(any(name.endswith(stale.name) for name in members))

    def test_failed_rerender_keeps_last_successful_score_and_zip(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            run = self.source_run(temp)
            app.execute(run)
            request = app.read_json(run / "request.json") | {
                "stages": ["source", "score"],
                "parts": ["guitar"],
                "formats": ["mid", "musicxml"],
            }
            app.write_json(run / "request.json", request)
            fail = False

            def worker(args: list[str], _log: Path) -> None:
                output = Path(args[args.index("--output") + 1])
                if "transcribe" in args:
                    app.write_json(
                        output,
                        {"notes": [{"pitch": 64, "start_seconds": 0.1, "end_seconds": 0.35}]},
                    )
                elif fail:
                    raise RuntimeError("Engraving failed")
                else:
                    output.write_text("<score-partwise/>")
                    (output.parent / "guide.mid").write_bytes(b"test MIDI fixture")

            with patch.object(app, "command", side_effect=worker):
                app.execute(run)
                kept = sorted(run.glob("scores/guitar/*/score.musicxml"))
                self.assertEqual(len(kept), 1)
                with ZipFile(run / "delivery.zip") as archive:
                    before = sorted(archive.namelist())
                fail = True
                app.execute(run)
            self.assertIn(
                "Engraving failed", app.read_json(run / "review.json")["issues"][0]["message"]
            )
            self.assertEqual(kept[0].read_text(), "<score-partwise/>")
            self.assertTrue(kept[0].with_name("guide.mid").is_file())
            with ZipFile(run / "delivery.zip") as archive:
                self.assertEqual(sorted(archive.namelist()), before)

    def test_local_worker_manifest_requires_model_and_target_identity(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            run = root / "run"
            asset = root / "weights"
            asset.write_bytes(b"model fixture")
            registry = root / "config/separation-models.json"
            model = {
                "id": "bs-roformer-sw-fixed-installed",
                "config": str(asset),
                "checkpoint": str(asset),
                "assets": [],
            }
            app.write_json(registry, {"models": [model]})
            python = root / "environments/msst/bin/python"
            python.parent.mkdir(parents=True)
            python.touch()
            source = {
                "sha256": "source",
                "file": str(run / "input.flac"),
                "audio": {"duration_seconds": 1},
            }
            assets = {str(asset): app.file_hash(asset)}
            revision = app.fingerprint(["source", ["guitar"], "guitar-bsroformer", model, assets])
            output = run / "stems/guitar-bsroformer" / revision
            output.mkdir(parents=True)
            stem = {"name": "guitar", "duration_seconds": 1}
            for extension in ("mp3", "flac"):
                path = output / f"guitar.{extension}"
                path.write_bytes(b"stem fixture")
                stem[extension] = str(path)
                stem[extension + "_sha256"] = app.file_hash(path)
            manifest = {
                "input_sha256": "source",
                "status": "completed",
                "stems": [stem],
                "model_sha256": app.fingerprint({"settings": model, "assets": assets}),
                "targets": ["guitar"],
            }
            request = {"parts": ["guitar"], "local_models": ["guitar-bsroformer"]}
            manifest_path = output / "manifest.json"
            with (
                patch.object(app, "ROOT", root),
                patch.object(app, "assets_root", return_value=root),
                patch.object(app, "current_source", return_value=source),
                patch.object(app, "command") as worker,
            ):
                for change in ({"model_sha256": "previous"}, {"targets": ["bass"]}):
                    app.write_json(manifest_path, manifest | change)
                    state = app.separation_stage(run, request)
                    self.assertEqual(state["status"], "partial")
                    self.assertIn(
                        "source, model or targets", state["models"]["guitar-bsroformer"]["error"]
                    )
                self.assertEqual(worker.call_count, 2)
                app.write_json(manifest_path, manifest)
                self.assertEqual(app.separation_stage(run, request)["status"], "completed")
                self.assertEqual(worker.call_count, 2)


if __name__ == "__main__":
    unittest.main()
