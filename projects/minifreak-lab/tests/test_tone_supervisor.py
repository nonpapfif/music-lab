import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from tools import tone_supervisor as supervisor


class ToneSupervisorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run_path = Path(self.temp.name).resolve()
        self.state_path = self.run_path / "state.json"
        self.source = self.run_path / "source"
        (self.source / "tools").mkdir(parents=True)
        shutil.copy2(supervisor.__file__, self.source / "tools/tone_supervisor.py")
        for folder in ("jobs", "plan", "cases", "tones"):
            (self.run_path / folder).mkdir()
        supervisor.write(self.run_path / "plan/plan.json", {"sample": True})
        source_hash = supervisor.hashes(self.source)
        self.config: dict[str, Any] = {
            "python": sys.executable,
            "pins": {},
            "frozen": {
                "source": source_hash,
                "plan": supervisor.hashes(self.run_path / "plan"),
            },
            "source_digest": supervisor.digest(source_hash),
            "input_digest": "input-fixture",
        }
        supervisor.write(self.run_path / "config.json", self.config)
        self.state: dict[str, Any] = {
            "phase": "prepared",
            "cursor": 0,
            "job": None,
            "completed": [],
            "config_digest": supervisor.digest(self.config),
            "run_token": "fixture",
        }
        supervisor.write(self.state_path, self.state)

    def pending(
        self, name: str = "sample", code: str = "print('durable output')",
    ) -> dict[str, Any]:
        job = {
            "id": "job-fixture",
            "token": "fixture-job-token",
            "source_digest": self.config["source_digest"],
            "input_digest": self.config["input_digest"],
            "name": name,
            "argv": [sys.executable, "-c", code],
        }
        self.state["job"] = job
        self.state["phase"] = name
        (self.run_path / "jobs" / job["id"]).mkdir()
        supervisor.write(self.state_path, self.state)
        return job

    def wait_for_claim(self, child: subprocess.Popen[bytes]) -> None:
        claim = self.run_path / "jobs/job-fixture/claim.json"
        until = time.monotonic() + 5
        while not claim.exists() and child.poll() is None and time.monotonic() < until:
            time.sleep(0.01)
        if not claim.exists():
            self.fail((claim.parent / "worker.log").read_text())

    def test_lock_collision(self) -> None:
        with supervisor.run_lock(self.run_path):
            with self.assertRaises(BlockingIOError), supervisor.run_lock(self.run_path):
                self.fail("The second controller acquired the same lock")

    def test_real_detached_exit_receipt(self) -> None:
        job = self.pending(code="import sys; print('durable output'); sys.exit(7)")
        with supervisor.spawn_worker(self.run_path, job) as child:
            self.assertEqual(child.wait(timeout=10), 0)
        state, receipt = supervisor.job_status(self.run_path, job)
        self.assertEqual(state, "exited")
        assert receipt is not None
        self.assertEqual(receipt["returncode"], 7)
        self.assertEqual(
            (self.run_path / "jobs/job-fixture/stdout.log").read_text(), "durable output\n",
        )
        self.assertEqual(receipt["identity"]["pid"], child.pid)
        self.assertIn(job["token"], receipt["identity"]["command"])

    def test_controller_restart_waits_for_live_worker_without_duplicate(self) -> None:
        marker = self.run_path / "executions.txt"
        code = (
            "import time; from pathlib import Path; "
            f"p = Path({str(marker)!r}); "
            "p.write_text((p.read_text() if p.exists() else '') + 'started\\n'); "
            "time.sleep(0.8)"
        )
        job = self.pending(code=code)
        (self.run_path / "pause").touch()
        with supervisor.spawn_worker(self.run_path, job) as child:
            self.wait_for_claim(child)
            self.assertEqual(supervisor.job_status(self.run_path, job)[0], "running")
            with (
                patch.object(supervisor, "stages", return_value=[job]),
                patch.object(supervisor, "spawn_worker") as spawn,
            ):
                supervisor.run_controller(self.run_path)
                spawn.assert_not_called()
            self.assertEqual(child.wait(timeout=10), 0)
        resumed = supervisor.read(self.state_path)
        self.assertEqual(resumed["phase"], "paused")
        self.assertEqual(resumed["completed"], [job])
        self.assertEqual(marker.read_text(), "started\n")

    def test_ambiguous_worker_is_never_respawned(self) -> None:
        job = self.pending()
        for claim in (False, True):
            with self.subTest(claim=claim):
                if claim:
                    supervisor.write(self.run_path / "jobs/job-fixture/claim.json", {
                        "job_digest": supervisor.digest(job),
                        "identity": {
                            "pid": os.getpid(),
                            "started": "Different process start",
                            "command": " ".join(supervisor.worker_argv(self.run_path, job)),
                        },
                    })
                supervisor.write(self.state_path, self.state)
                with (
                    patch.object(supervisor, "stages", return_value=[job]),
                    patch.object(supervisor, "spawn_worker") as spawn,
                    self.assertRaises(supervisor.GuardError),
                ):
                    supervisor.run_controller(self.run_path)
                spawn.assert_not_called()
                self.assertEqual(supervisor.read(self.state_path)["phase"], "investigate")

    def test_exit_without_receipt_stops(self) -> None:
        job = self.pending()
        with supervisor.spawn_worker(self.run_path, job) as child:
            self.assertEqual(child.wait(timeout=10), 0)
        (self.run_path / "jobs/job-fixture/receipt.json").unlink()
        with self.assertRaisesRegex(supervisor.GuardError, "without an independent exit receipt"):
            supervisor.job_status(self.run_path, job)

    def test_pause_prevents_first_job(self) -> None:
        (self.run_path / "pause").touch()
        with (
            patch.object(supervisor, "stages", return_value=[{"name": "sample"}]),
            patch.object(supervisor, "spawn_worker") as spawn,
        ):
            supervisor.run_controller(self.run_path)
            spawn.assert_not_called()
        self.assertEqual(supervisor.read(self.state_path)["phase"], "paused")

    def test_source_mutation_invalidates_completion(self) -> None:
        supervisor.write(self.state_path, {**self.state, "phase": "complete"})
        (self.source / "changed.py").write_text("changed = True\n")
        with self.assertRaisesRegex(supervisor.GuardError, "Frozen source changed"):
            supervisor.run_controller(self.run_path)
        self.assertEqual(supervisor.read(self.state_path)["phase"], "investigate")

    def test_test_log_requires_named_modules(self) -> None:
        job = self.pending("tests")
        log = self.run_path / "jobs/job-fixture/stderr.log"
        log.write_text(
            "test_sample (test_intent.Sample.test_sample) ... ok\n"
            "Ran 1 test in 0.001s\n"
            "OK\n"
        )
        failure = supervisor.stage_failure(
            self.run_path, job, {"returncode": 0, "timed_out": False},
        )
        self.assertIsNotNone(failure)
        assert failure is not None
        self.assertIn("test_tone_supervisor", failure)

    def test_review_cannot_accept_missing_mechanical_evidence(self) -> None:
        job = self.pending("review")
        folder = self.run_path / "jobs" / job["id"]
        with patch.object(supervisor, "stages", return_value=[{"name": "tests"}]):
            job["evidence_digest"] = supervisor.prepare_review(
                self.run_path, folder, self.state, self.config,
            )
            review_path = folder / "review.json"
            supervisor.write(review_path, {
                "source_digest": self.config["source_digest"],
                "evidence_digest": job["evidence_digest"],
                "decision": "pass",
                "evidence": ["Fixture approval"],
                "exact_tests": [],
                "proposed_fix": "",
            })
            receipt = {
                "returncode": 0,
                "timed_out": False,
                "review_hash": supervisor.hashes(review_path)["."],
            }
            with (
                patch.object(supervisor, "job_status", return_value=("exited", receipt)),
                self.assertRaisesRegex(supervisor.GuardError, "failed mechanical evidence"),
            ):
                supervisor.review_phase(self.run_path, self.state, self.config, job)
            (self.run_path / "calibration.json").write_text("{}")
            with (
                patch.object(supervisor, "job_status", return_value=("exited", receipt)),
                self.assertRaisesRegex(supervisor.GuardError, "Reviewed evidence changed"),
            ):
                supervisor.review_phase(self.run_path, self.state, self.config, job)
