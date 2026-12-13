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
import pytest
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


def write_tone(path: Path, frequency: float, seconds: float = 1.0) -> None:
    samples = np.arange(round(16000 * seconds)) / 16000
    sf.write(path, 0.2 * np.sin(2 * np.pi * frequency * samples), 16000)


class CopyRun:
    def __init__(self, root: Path) -> None:
        self.original = root / "tone.wav"
        write_tone(self.original, 220)
        self.run = app.initialize(
            Namespace(
                song="Tone",
                input=str(self.original),
                url=None,
                start=0.0,
                end=1.0,
                models=None,
                stages=["source", "score"],
                parts=["guitar"],
                formats=["mid"],
                run_root=str(root),
            )
        )
        self.inputs: dict[str, Path] = {}
        self.states: list[dict] = []
        self.fail = ""
        self.bpm = 96
        self.separations = 0

    def resume(self, **changes: Any) -> dict:
        self.inputs.clear()
        self.states.clear()
        request = self.run / "request.json"
        if changes:
            app.write_json(request, app.read_json(request) | changes)
        return app.execute(self.run)

    def delivery(self) -> dict[str, bytes]:
        import hashlib

        with ZipFile(self.run / "delivery.zip") as archive:
            names = archive.namelist()
            assert len(names) == len(set(names))
            assert archive.testzip() is None
            index = json.loads(archive.read("delivery-manifest.json"))
            assert index == app.read_json(self.run / "delivery-manifest.json")
            files = {name: archive.read(name) for name in names if name != "delivery-manifest.json"}
        assert index["artifacts"] == {
            name: hashlib.sha256(payload).hexdigest() for name, payload in files.items()
        }
        return files

    def command(self, args: list[str], log: Path) -> None:
        self.states.append(app.read_json(self.run / "workflow.json"))
        if self.fail and self.fail in args:
            raise RuntimeError(f"{self.fail} failed")
        if "yt_dlp" in args:
            template = args[args.index("--output") + 1]
            write_tone(Path(template.replace("%(ext)s", "wav")), 220)
            return
        if "-i" in args:
            data, rate = sf.read(args[args.index("-i") + 1])
            start = round(float(args[args.index("-ss") + 1]) * rate) if "-ss" in args else 0
            size = round(float(args[args.index("-t") + 1]) * rate) if "-t" in args else len(data)
            sf.write(args[-1], data[start : start + size], rate)
            return
        source = Path(args[args.index("--input") + 1])
        target = Path(args[args.index("--output") + 1])
        if "features" in args:
            section = {"start_seconds": 0, "rms": 0.12, "spectral_centroid_hz": 440}
            app.write_json(
                target,
                {
                    "estimated_bpm": self.bpm,
                    "duration_seconds": sf.info(source).duration,
                    "sections": [section],
                },
            )
        elif "transcribe" in args:
            part = args[args.index("--part") + 1]
            self.inputs[part] = source
            pitches = {"guitar": [64], "keyboard": [48, 60], "bass": [36]}[part]
            notes = [{"pitch": p, "start_seconds": 0, "end_seconds": 0.25} for p in pitches]
            app.write_json(target, {"notes": notes})
        elif "engrave" in args:
            manifest = app.read_json(source / "score-manifest.json")
            for name in manifest["formats"]:
                if name != self.fail:
                    (source / app.SCORE_FORMATS[name]).write_text(f"{manifest['part']} {name}")
        elif "local_separate" in args:
            self.separations += 1
            self.separate(source, target, args[args.index("--targets") + 1 :])
        else:
            pytest.fail(f"Unexpected worker for {log.name}")

    def separate(self, source: Path, folder: Path, targets: list[str]) -> None:
        from stem_separation.separation_model_worker import model_sha256

        folder.mkdir(parents=True)
        model = fixture_model()
        stems = []
        for i, name in enumerate(targets):
            item: dict[str, Any] = {"name": name, "duration_seconds": 1}
            for ext in ("flac", "mp3"):
                path = folder / f"{name}.{ext}"
                write_tone(path, 110 * (i + 1))
                item[ext] = str(path)
                item[ext + "_sha256"] = app.file_hash(path)
            stems.append(item)
        app.write_json(
            folder / "manifest.json",
            {
                "input_sha256": app.file_hash(source),
                "model_sha256": model_sha256(model),
                "targets": targets,
                "status": "completed",
                "stems": stems,
            },
        )


def fixture_model() -> dict:
    models = app.read_models(app.ROOT / "config/separation-models.json")
    return next(item for item in models if item["id"] == "bs-roformer-sw-fixed-installed")


@pytest.fixture
def job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> CopyRun:
    monkeypatch.setenv("MCOPY_ASSETS_ROOT", str(tmp_path))
    monkeypatch.setenv("MCOPY_CONFIG", str(app.ROOT / "config.json"))
    copy = CopyRun(tmp_path)
    monkeypatch.setattr(app, "command", copy.command)
    return copy


@pytest.fixture
def separated(job: CopyRun, tmp_path: Path) -> CopyRun:
    model = fixture_model()
    assets = [model["config"], model["checkpoint"], *(a["path"] for a in model["assets"])]
    for path in [tmp_path / "environments/msst/bin/python", *map(Path, assets)]:
        assert path.resolve().is_relative_to(tmp_path.resolve())
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"synthetic")
    job.resume(stages=["source", "separation", "score"], parts=["keyboard"])
    return job


def test_keyboard_uses_piano_and_auxiliary_bass_but_only_delivers_requested_score(
    separated: CopyRun,
) -> None:
    job = separated
    assert job.resume()["stages"]["separation"]["status"] == "completed"
    assert job.separations == 1
    assert {key: path.name for key, path in job.inputs.items()} == {
        "keyboard": "piano.flac",
        "bass": "bass.flac",
    }
    files = job.delivery()
    review = json.loads(files["review.json"])
    prefix = f"scores/keyboard/{review['revision']}"
    assert set(review["parts"]) == {"keyboard"}
    assert review["parts"]["keyboard"]["retained_events"] == 1
    section = json.loads(files[f"{prefix}/section-0000.json"])
    assert [event["pitches"] for event in section["events"]] == [[60]]
    assert set(files) == {
        "source.json",
        "separation.json",
        "review.json",
        f"{prefix}/guide.mid",
        f"{prefix}/score-manifest.json",
        f"{prefix}/section-0000.json",
        *(str(path.with_suffix(".mp3").relative_to(job.run)) for path in job.inputs.values()),
    }


def test_stem_override_replaces_only_requested_input(separated: CopyRun, tmp_path: Path) -> None:
    supplied = tmp_path / "keys.flac"
    write_tone(supplied, 262)
    bass = separated.inputs["bass"]
    separated.resume(stems={"keyboard": str(supplied)})
    assert separated.inputs == {"keyboard": supplied, "bass": bass}
    part = json.loads(separated.delivery()["review.json"])["parts"]["keyboard"]
    assert part["input_kind"] == "stem"
    assert part["input_sha256"] == app.file_hash(supplied)


@pytest.mark.parametrize("fault", ["digest", "duration"])
def test_failed_separation_retry_preserves_only_valid_stems(separated: CopyRun, fault: str) -> None:
    job = separated
    piano = job.inputs["keyboard"]
    kept = piano.with_suffix(".mp3")
    snapshot = (piano.read_bytes(), kept.read_bytes())
    if fault == "digest":
        write_tone(job.inputs["bass"], 440)
    else:
        path = piano.parent / "manifest.json"
        manifest = app.read_json(path)
        next(stem for stem in manifest["stems"] if stem["name"] == "bass")["duration_seconds"] = 2
        app.write_json(path, manifest)
    job.fail = "local_separate"
    state = job.resume()
    assert state["status"] == state["stages"]["separation"]["status"] == "partial"
    files = job.delivery()
    model = json.loads(files["separation.json"])["models"]["guitar-bsroformer"]
    assert model["status"] == "partial" and model["error"] == "local_separate failed"
    assert [s["name"] for s in model["stems"]] == ["piano"]
    assert [name for name in files if name.endswith(".mp3")] == [str(kept.relative_to(job.run))]
    assert (piano.read_bytes(), files[str(kept.relative_to(job.run))]) == snapshot
    assert job.inputs == {"keyboard": piano, "bass": job.run / "source/input.flac"}


def test_missing_model_and_unsupported_vocals_never_report_completion(job: CopyRun) -> None:
    state = job.resume(stages=["source", "separation", "score"], parts=["vocals"])
    assert state["status"] == "partial"
    assert state["stages"]["score"]["status"] == "blocked"
    files = job.delivery()
    assert set(files) == {"source.json", "separation.json", "review.json"}
    assert (
        json.loads(files["separation.json"])["models"]["guitar-bsroformer"]["status"] == "blocked"
    )
    assert json.loads(files["review.json"])["issues"][0]["part"] == "vocals"
    assert not job.inputs


def test_input_replacement_invalidates_prepared_source_stems_features_and_delivery(
    separated: CopyRun,
) -> None:
    job = separated
    job.resume(stages=list(app.STAGES))
    before = job.delivery()
    old_review = json.loads(before["review.json"])
    old_stems = list(job.inputs.values())
    write_tone(job.original, 523)
    state = job.resume(stages=["source", "score", "effects"])
    assert state["stages"]["effects"]["status"] == "blocked"
    files = job.delivery()
    current = json.loads(files["review.json"])
    assert current["revision"] != old_review["revision"]
    assert current["source_sha256"] != old_review["source_sha256"]
    assert current["timeline"]["bpm"] == 120
    assert current["parts"]["keyboard"]["input_kind"] == "full_mix"
    assert set(job.inputs.values()) == {job.run / "source/input.flac"}
    assert set(files) & set(before) == {"source.json", "review.json"}
    assert all(path.is_file() for path in old_stems)
    assert all(Path(path).is_file() for path in old_review["artifacts"])


def test_changed_tempo_and_format_publish_new_revision_then_skip_score(job: CopyRun) -> None:
    stages = ["source", "analysis", "score", "effects"]
    job.resume(stages=stages)
    first = json.loads(job.delivery()["review.json"])
    job.bpm = 110
    job.resume()
    files = job.delivery()
    second = json.loads(files["review.json"])
    effects = json.loads(files["effects.json"])
    assert first["revision"] != second["revision"] == effects["score_revision"]
    assert effects["timeline"]["bpm"] == 110
    assert effects["sections"][0]["end_seconds"] == 1
    job.resume(formats=["musicxml"])
    files = job.delivery()
    third = json.loads(files["review.json"])
    assert third["revision"] != second["revision"]
    assert [
        name for name in files if name.startswith("scores/") and not name.endswith(".json")
    ] == [f"scores/guitar/{third['revision']}/score.musicxml"]
    job.resume(stages=["source", "effects"])
    files = job.delivery()
    assert set(files) == {"source.json", "effects.json"}
    assert json.loads(files["effects.json"])["score_revision"] is None


def test_incomplete_new_render_does_not_borrow_prior_files(job: CopyRun) -> None:
    job.resume()
    old = Path(json.loads(job.delivery()["review.json"])["artifacts"][0])
    saved = old.read_bytes()
    job.fail = "musicxml"
    state = job.resume(formats=["mid", "musicxml"])
    assert state["stages"]["score"]["status"] == "blocked"
    files = job.delivery()
    assert set(files) == {"source.json", "review.json"}
    assert "outputs missing" in json.loads(files["review.json"])["issues"][0]["message"]
    assert old.read_bytes() == saved


def test_bad_explicit_stem_duration_blocks_only_that_part(job: CopyRun, tmp_path: Path) -> None:
    short = tmp_path / "short.flac"
    write_tone(short, 440, 0.3)
    state = job.resume(parts=["guitar", "bass"], stems={"guitar": str(short)})
    assert state["stages"]["score"]["status"] == "partial"
    review = json.loads(job.delivery()["review.json"])
    assert list(review["parts"]) == ["bass"]
    assert "duration" in review["issues"][0]["message"]
    assert set(job.inputs) == {"bass"}


def test_stem_changed_during_transcription_cannot_supply_a_score(job: CopyRun) -> None:
    stem = job.original.with_suffix(".flac")
    write_tone(stem, 110)

    def change_stem(args: list[str], log: Path) -> None:
        job.command(args, log)
        if "transcribe" in args:
            write_tone(stem, 330)

    with patch.object(app, "command", side_effect=change_stem):
        state = job.resume(stems={"guitar": str(stem)})
    assert state["stages"]["score"]["status"] == "blocked"
    review = json.loads(job.delivery()["review.json"])
    assert not review["artifacts"] and "input changed" in review["issues"][0]["message"]


def test_crop_change_replaces_source_but_interrupted_prepare_keeps_last_flac(job: CopyRun) -> None:
    job.resume(stages=["source"])
    old = json.loads(job.delivery()["source.json"])
    job.resume(start=0.25, end=0.75)
    current = json.loads(job.delivery()["source.json"])
    assert old["sha256"] != current["sha256"] and current["audio"]["duration_seconds"] == 0.5

    def interrupt(args: list[str], log: Path) -> None:
        job.command(args, log)
        write_tone(job.original, 555)

    with patch.object(app, "command", side_effect=interrupt):
        state = job.resume(start=0.1)
    assert state["stages"]["source"]["status"] == "blocked"
    assert app.file_hash(Path(current["file"])) == current["sha256"]
    assert not job.delivery()


def test_unverified_url_source_reuses_download_on_recrop(job: CopyRun) -> None:
    url = "https://youtu.be/synthetic"
    job.resume(stages=["source"], input=None, url=url, start=None, end=None)
    first = json.loads(job.delivery()["source.json"])
    assert first["status"] == "partial" and not first["boundary_verified"]
    job.fail = "yt_dlp"
    state = job.resume(start=0.1, end=0.9)
    assert state["status"] == "completed"
    source = json.loads(job.delivery()["source.json"])
    assert source["original_sha256"] == first["original_sha256"]
    assert source["sha256"] != first["sha256"]


def test_packaging_failure_preserves_prior_verified_archive(job: CopyRun) -> None:
    job.resume()
    saved = (job.run / "delivery.zip").read_bytes()
    index = app.read_json(job.run / "delivery-manifest.json")["artifacts"]
    (job.run / "review.json").write_text("{}")
    with pytest.raises(app.Blocked, match="changed after stage validation"):
        app.package(job.run, index)
    assert (job.run / "delivery.zip").read_bytes() == saved
    assert json.loads(job.delivery()["review.json"])["artifacts"]


def test_reduction_handles_duplicates_last_grid_and_unplayable_notes() -> None:
    def note(pitch: int, start: float, end: float) -> dict:
        return {"pitch": pitch, "start_seconds": start, "end_seconds": end}

    notes = [
        note(64, 0, 0.1),
        note(64, 0.001, 0.25),
        note(11, 0.5, 0.7),
        note(65, 0.999, 1.2),
        note(68, 1.0, 1.1),
    ]
    events, edits = app.reduce_notes("guitar", notes, [], 120, 1)
    assert [e["pitches"] for e in events] == [[64], [65]]
    assert events[0]["duration_beats"] == 0.5
    assert events[-1]["start_beat"] + events[-1]["duration_beats"] == 2
    for reason in ("duplicate attack", "below standard tuning", "out-of-bounds"):
        assert any(reason in edit for edit in edits)
    assert not app.score_evidence_errors(arrangement(events=events, bpm=120), "guitar", notes, 1)


def test_playability_rejects_invalid_tab_timing_pitch_and_recording_boundary() -> None:
    score = arrangement()
    score.events[0].strings = [0]
    score.events[0].start_beat = -1
    score.events[0].pitches = [130, 47]
    errors = app.score_errors(score)
    for reason in ("invalid string", "missing TAB", "invalid timing", "invalid MIDI"):
        assert any(reason in error for error in errors)
    assert "Invalid tempo or meter" in app.score_errors(arrangement(bpm=0))
    assert "No playable" in app.score_errors(arrangement(events=[]))[0]
    errors = app.score_evidence_errors(arrangement(), "guitar", [], 0.1)
    assert "Event crosses the recording boundary" in errors


def test_no_playable_candidates_block_score_without_engraving(job: CopyRun) -> None:
    def silent(args: list[str], log: Path) -> None:
        if "transcribe" in args:
            app.write_json(Path(args[args.index("--output") + 1]), {"notes": []})
        elif "engrave" in args:
            pytest.fail("No playable evidence to engrave")
        else:
            job.command(args, log)

    with patch.object(app, "command", side_effect=silent):
        state = job.resume()
    assert state["stages"]["score"]["status"] == "blocked"
    files = job.delivery()
    assert set(files) == {"source.json", "review.json"}
    assert "No playable" in json.loads(files["review.json"])["issues"][0]["message"]


def test_competing_resume_does_not_overwrite_workflow_or_archive(job: CopyRun) -> None:
    job.resume(stages=["source"])
    status = job.run / "workflow.json"
    archive = job.run / "delivery.zip"
    before = (status.read_bytes(), archive.read_bytes())
    with app.run_lock(job.run), pytest.raises(app.Blocked, match="Another worker"):
        app.execute(job.run)
    assert (status.read_bytes(), archive.read_bytes()) == before


def test_source_crop_has_same_identity_without_optional_timeline_package(job: CopyRun) -> None:
    job.resume(stages=["source"], start=0.1, end=0.5)
    expected = json.loads(job.delivery()["source.json"])
    job.resume(end=0.7)
    with patch.object(app, "find_spec", return_value=None):
        job.resume(end=0.5)
    assert json.loads(job.delivery()["source.json"]) == expected


@pytest.mark.parametrize("url", [None, "https://example.invalid/unsupported"])
def test_unavailable_input_blocks_before_worker_start(job: CopyRun, url: str | None) -> None:
    state = job.resume(stages=["source"], input=None, url=url)
    assert state["stages"]["source"]["status"] == "blocked"
    assert not job.states and not job.delivery()


def test_cli_rejects_conflicting_references_and_duplicate_stem_labels(tmp_path: Path) -> None:
    start = ["music_copy.py", "run", "Tone", "--run-root", str(tmp_path)]
    for flags, message in [
        (["--input", "tone.wav", "--url", "https://youtu.be/synthetic"], "one reference"),
        (["--stem", "bass=a.flac", "--stem", "bass=b.flac"], "one --stem"),
    ]:
        with patch("sys.argv", start + flags), pytest.raises(ValueError, match=message):
            app.main()
    assert not list(tmp_path.iterdir())


def test_unplayable_two_note_grip_keeps_one_pitch_with_omission_evidence() -> None:
    notes = [{"pitch": pitch, "start_seconds": 0, "end_seconds": 1} for pitch in (40, 41)]
    events, changes = app.reduce_notes("guitar", notes, [], 120, 1)
    assert len(events) == len(changes) == 1
    assert "omitted" in changes[0]
    assert not app.score_evidence_errors(arrangement(events=events, bpm=120), "guitar", notes, 1)


def test_runtime_preserves_arguments_and_launches_only_configured_interpreter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from musiccopy import runtime

    monkeypatch.setenv("MCOPY_ASSETS_ROOT", str(tmp_path))
    monkeypatch.delenv("MCOPY_PYTHON", raising=False)
    with pytest.raises(FileNotFoundError, match="MCOPY_PYTHON"):
        runtime.launch("copy", ["doctor"])
    monkeypatch.setenv("MCOPY_PYTHON", sys.executable)
    args = ["status", "0123456789", "--run-root", str(tmp_path / "test runs")]
    with patch.object(runtime.subprocess, "call", return_value=7) as call:
        assert runtime.launch("copy", args) == 7
        call.assert_called_once_with([sys.executable, str(app.ROOT / "music_copy.py"), *args])
        call.reset_mock()
        assert runtime.launch("separation", ["check"]) == 7
        argv = call.call_args.args[0]
        assert argv[:2] == [sys.executable, "-I"] and argv[-2:] == [
            "separation_orchestrator",
            "check",
        ]


def test_cli_background_worker_and_status_use_same_run_root(tmp_path: Path) -> None:
    import os

    args = [
        "music_copy.py",
        "run",
        "Synthetic",
        "--run-root",
        str(tmp_path),
        "--background",
        "--parts",
        "guitar",
        "guitar",
        "--formats",
        "mid",
        "mid",
        "--stem",
        "guitar=tone.flac",
    ]
    out = StringIO()
    with (
        patch("sys.argv", args),
        patch.object(app.subprocess, "Popen") as worker,
        redirect_stdout(out),
    ):
        worker.return_value.pid = 123
        app.main()
    result = json.loads(out.getvalue())
    run = Path(result["path"])
    assert run.parent == tmp_path and result["pid"] == 123
    assert worker.call_args.args[0][-4:] == ["worker", run.name, "--run-root", str(tmp_path)]
    request = app.read_json(run / "request.json")
    assert request["parts"] == ["guitar"] and request["formats"] == ["mid"]
    assert request["stems"] == {"guitar": str(Path("tone.flac").resolve())}
    status = subprocess.run(
        [sys.executable, "-m", "studio", "copy", "status", run.name, "--run-root", str(tmp_path)],
        env={**os.environ, "MCOPY_PYTHON": sys.executable},
        cwd=app.ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(status.stdout) == app.read_json(run / "workflow.json")


def test_failed_rerender_never_publishes_a_truncated_cached_score(job: CopyRun) -> None:
    job.resume()
    files = job.delivery()
    name = next(name for name in files if name.endswith(".mid"))
    (job.run / name).write_bytes(files[name][:1])
    job.fail = "engrave"
    job.resume()
    assert job.delivery().get(name) in (None, files[name])


def test_kept_score_retains_its_verified_part_evidence(job: CopyRun) -> None:
    job.resume()
    before = json.loads(job.delivery()["review.json"])
    job.fail = "engrave"
    job.resume()
    after = json.loads(job.delivery()["review.json"])
    expected = before["parts"]["guitar"]
    kept = after["parts"].get("guitar", {})
    for key in ("input_sha256", "input_kind", "tuning", "omissions"):
        assert kept.get(key) == expected[key]


def test_effects_cannot_claim_a_failed_score_revision(job: CopyRun) -> None:
    job.resume(stages=["source", "analysis", "score", "effects"])
    (job.run / "review.tmp").mkdir()
    job.resume(parts=["bass"])
    files = job.delivery()
    effects = json.loads(files["effects.json"])
    delivered = json.loads(files.get("review.json", b"{}"))
    assert effects["score_revision"] == delivered.get("revision")
    assert effects["timeline"] == delivered.get("timeline")


def test_effects_drop_a_stale_score_after_same_request_failure(job: CopyRun) -> None:
    job.resume(stages=["source", "analysis", "score", "effects"])
    (job.run / "review.tmp").mkdir()
    job.resume()
    files = job.delivery()
    effects = json.loads(files["effects.json"])
    assert "review.json" not in files and effects["score_revision"] is None


def test_unreadable_previous_review_does_not_block_score(job: CopyRun) -> None:
    job.resume(stages=["source", "analysis", "score"])
    (job.run / "review.json").write_text("{")
    (job.run / "delivery-manifest.json").write_text("[")
    job.resume()
    assert json.loads(job.delivery()["review.json"])["parts"]


def test_successful_resume_clears_obsolete_delivery_error(job: CopyRun) -> None:
    output = job.run / "delivery.zip"
    output.mkdir()
    job.resume(stages=["source"])
    output.rename(job.run / "parked")
    state = job.resume()
    assert state["status"] == "completed" and not state.get("delivery_error")


def test_running_resume_does_not_report_completion_from_previous_attempt(job: CopyRun) -> None:
    job.resume(stages=["source"])
    write_tone(job.original, 330)
    job.resume()
    active = job.states[-1]
    assert active["status"] != "completed" and not active.get("finished_at")


def test_unverified_partial_crop_does_not_claim_the_full_recording(job: CopyRun) -> None:
    job.resume(stages=["source"], start=0.25, end=None)
    source = json.loads(job.delivery()["source.json"])
    assert "Full recording retained" not in source["issues"][0]["message"]


def test_untrimmed_source_still_reports_the_full_recording(job: CopyRun) -> None:
    job.resume(stages=["source"], start=None, end=None)
    source = json.loads(job.delivery()["source.json"])
    assert "Full recording retained" in source["issues"][0]["message"]


if __name__ == "__main__":
    unittest.main()
