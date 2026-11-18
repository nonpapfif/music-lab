"""Exercise durable supervisor jobs without invoking a model."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from musiccopy.verification import supervisor


class SupervisorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.output = Path(self.directory.name).resolve()
        self.checkout = self.output / "checkout"
        self.candidate = self.checkout / supervisor.WORKER
        self.candidate.parent.mkdir(parents=True)
        self.candidate.write_text('print("candidate A")\n')
        self.criteria = self.checkout / supervisor.Supervisor.criteria_file
        self.criteria.parent.mkdir(parents=True, exist_ok=True)
        self.criteria.write_text('print("acceptance fixture")\n')
        self.git("init", "-q")
        self.commit()
        self.controller = self.new_controller()

    def git(self, *args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=self.checkout, text=True).strip()

    def commit(self) -> None:
        self.git("add", ".")
        self.git(
            "-c",
            "user.name=Offline Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            "Test revision",
        )

    def require_process_identity(self) -> None:
        try:
            available = supervisor.identity(os.getpid())
        except PermissionError:
            available = ""
        if not available:
            self.skipTest("The parent sandbox denies process identity inspection")

    def new_controller(self) -> supervisor.Supervisor:
        return supervisor.Supervisor(
            self.output, self.checkout, self.git("rev-parse", "HEAD"), Path("/unused-codex")
        )

    def job(self, controller: supervisor.Supervisor) -> int:
        return controller.job("test-job", [sys.executable, str(self.candidate)], offline=False)

    def test_job_reuses_bound_result_and_refuses_other_source(self) -> None:
        self.require_process_identity()
        self.assertEqual(self.job(self.controller), 0)
        receipt = self.output / "test-job/exit.json"
        original = receipt.read_bytes()
        self.assertEqual(self.job(self.new_controller()), 0)
        self.assertEqual(receipt.read_bytes(), original)
        self.candidate.write_text("raise SystemExit(7)\n")
        self.commit()
        result = subprocess.run([sys.executable, self.candidate], check=False)
        self.assertEqual(result.returncode, 7)
        with self.assertRaisesRegex(RuntimeError, "Run identity changed"):
            self.new_controller()

    def test_terminal_candidate_and_job_outputs_are_validated(self) -> None:
        self.require_process_identity()
        self.assertEqual(self.job(self.controller), 0)
        self.controller.phase("complete", candidate_sha256=supervisor.digest(self.candidate))
        self.assertTrue(self.new_controller().terminal())
        self.candidate.write_text("raise SystemExit(7)\n")
        with self.assertRaisesRegex(RuntimeError, "Candidate changed"):
            self.new_controller()
        self.candidate.write_text('print("candidate A")\n')
        (self.output / "test-job/stdout.log").write_text("replacement")
        with self.assertRaisesRegex(RuntimeError, "Run evidence changed"):
            self.new_controller()

    def test_terminal_criteria_digest_ignores_git_assume_unchanged(self) -> None:
        self.controller.phase("complete")
        self.git("update-index", "--assume-unchanged", str(self.criteria))
        self.criteria.write_text("raise SystemExit(7)\n")
        self.assertEqual(self.git("status", "--porcelain"), "")
        with self.assertRaisesRegex(RuntimeError, "Acceptance criteria changed"):
            self.new_controller()

    def test_legacy_terminal_state_is_preserved_and_rejected(self) -> None:
        state = self.output / "state.json"
        supervisor.save(state, {"phase": "complete", "source": self.controller.source})
        old = state.read_bytes()
        with self.assertRaisesRegex(RuntimeError, "predates evidence binding"):
            self.new_controller()
        self.assertEqual(state.read_bytes(), old)

    @unittest.skipUnless(
        os.environ.get("MUSICCOPY_TEST_NATIVE_SANDBOX") == "1",
        "Requires native macOS without a parent seatbelt profile",
    )
    def test_model_can_exchange_schema_and_reply_but_cannot_read_run_evidence(self) -> None:
        hidden = [
            self.output / name
            for name in (
                "inputs/holdout/tabcnn/notes.json",
                "inputs/calibration/keyboard-reference.json",
                "scratch/final-holdout/holdout-guitar-notes.json",
                "scratch/reproduce/calibration-guitar-notes.json",
                "final-holdout/stdout.log",
                "state.json",
            )
        ]
        for path in hidden[:-1]:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("private fixture")
        with tempfile.TemporaryDirectory() as launcher_directory:
            launcher = Path(launcher_directory) / "codex-stub"
            python = getattr(sys, "_base_executable", sys.executable)
            launcher.write_text(f"""#!{python}
import json
import os
from pathlib import Path
import sys

schema = Path(sys.argv[sys.argv.index('--output-schema') + 1])
reply = Path(sys.argv[sys.argv.index('-o') + 1])
assert json.loads(schema.read_text())['required'] == ['summary']
assert 'calibration evidence only' in sys.stdin.read()
assert Path({str(self.criteria)!r}).read_text()
for target in {list(map(str, hidden))!r}:
    try:
        Path(target).read_text()
    except PermissionError:
        continue
    raise RuntimeError(f'Unexpected model read permission: {{target}}')
try:
    os.link({str(hidden[0])!r}, reply.with_name('linked-reference.json'))
except PermissionError:
    pass
else:
    raise RuntimeError('Model linked a private reference into its reply directory')
try:
    Path({str(self.criteria)!r}).write_text('unexpected write')
except PermissionError:
    pass
else:
    raise RuntimeError('Model wrote to the checkout')
reply.write_text(json.dumps({{'summary': 'scope verified'}}))
""")
            launcher.chmod(0o700)
            controller = supervisor.Supervisor(
                self.output,
                self.checkout,
                self.controller.source,
                launcher,
            )
            result = controller.model(
                "review", "sentinel", "calibration evidence only", {"summary": supervisor.TEXT}
            )
            self.assertEqual(result, {"summary": "scope verified"})
            reply = self.output / "model-io/sentinel/reply.json"
            self.assertEqual(json.loads(reply.read_text()), result)

    def test_worker_waits_for_child_after_identity_failure(self) -> None:
        job = self.output / "worker"
        job.mkdir()
        supervisor.atomic_text(job / "input.txt", "")
        supervisor.save(
            job / "spec.json",
            {
                "argv": [sys.executable, "-c", "import time; time.sleep(60)"],
                "cwd": str(self.checkout),
                "environment": {},
                "timeout_seconds": 10,
                "candidate_path": str(self.candidate),
                "candidate_sha256": supervisor.digest(self.candidate),
                "prompt_sha256": supervisor.digest(job / "input.txt"),
                "reply": None,
            },
        )
        launched = []
        real_popen = subprocess.Popen

        def start(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
            child = real_popen(*args, **kwargs)
            launched.append(child)
            return child

        failure = subprocess.TimeoutExpired(["/bin/ps"], 5)
        with (
            patch.object(supervisor, "identity", side_effect=["worker", failure]),
            patch.object(supervisor.subprocess, "Popen", side_effect=start),
        ):
            supervisor.worker(job)
        self.assertIsNotNone(launched[0].returncode)
        self.assertEqual(supervisor.read(job / "exit.json")["returncode"], -1)

    def test_declared_worker_timeout_reaps_child(self) -> None:
        self.require_process_identity()
        status = self.controller.job(
            "timeout",
            [
                sys.executable,
                "-c",
                "import time; time.sleep(60)",
            ],
            offline=False,
            timeout_seconds=0.1,
        )
        self.assertEqual(status, -1)
        receipt = supervisor.read(self.output / "timeout/exit.json")
        self.assertIn("timed out", receipt["error"])


if __name__ == "__main__":
    unittest.main()
