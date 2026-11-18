"""Verify real score evidence metrics and the native candidate boundary."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from musiccopy.verification import check_real_score as evaluator
from musiccopy.verification import supervisor

HISTORICAL_CANDIDATE = Path(__file__).resolve().parents[2] / "scripts/score_pilot_candidate.py"


def notes(duration: float = 0.1) -> list[dict]:
    return [
        {"pitch": 60 + index, "start_seconds": index / 2, "end_seconds": index / 2 + duration}
        for index in range(10)
    ]


class ScoreComparisonTests(unittest.TestCase):
    def test_historical_candidate_path_contains_standalone_source(self) -> None:
        self.assertEqual(HISTORICAL_CANDIDATE.read_bytes(), evaluator.CANDIDATE.read_bytes())

    def test_release_gate_rejects_long_notes_with_correct_onsets(self) -> None:
        result = evaluator.comparison(notes(5), notes(), details=False)
        self.assertEqual(result["precision"], 1)
        self.assertEqual(result["recall"], 1)
        self.assertEqual(result["median_onset_error_ms"], 0)
        self.assertEqual(result["median_release_error_ms"], 4900)
        self.assertFalse(result["passed"])

    def test_required_role_rejects_missing_riff_despite_passing_recall(self) -> None:
        candidate = notes()[:6]
        self.assertTrue(evaluator.comparison(candidate, notes(), details=True)["passed"])
        result = evaluator.comparison(
            candidate, notes(), details=True, essential_roles={"riff": [[6, 7], [8, 9]]}
        )
        self.assertEqual(result["missing_essential_roles"], ["riff"])
        self.assertFalse(result["passed"])

    def test_essential_role_accepts_a_frozen_alternative(self) -> None:
        result = evaluator.comparison(
            notes()[:6], notes(), details=True, essential_roles={"riff": [[6, 7], [4, 5]]}
        )
        self.assertTrue(result["passed"])
        self.assertTrue(result["essential_roles_reviewed"])


@unittest.skipUnless(
    os.environ.get("MUSICCOPY_TEST_NATIVE_SANDBOX") == "1",
    "Requires native macOS without a parent seatbelt profile",
)
class NativeScoreBoundaryTests(unittest.TestCase):
    def test_failed_final_holdout_is_terminal_and_never_reaches_review(self) -> None:
        prompts = []

        class OfflinePilot(supervisor.RealScoreSupervisor):
            def prepare_sandbox(self) -> None:
                pass

            def existing_tests(self) -> list[str]:
                return [sys.executable]

            def review(self, name: str, prompt: str, candidate: str | None = None) -> dict:
                prompts.append((name, prompt))
                return {"decision": "accept"}

        with tempfile.TemporaryDirectory() as scratch:
            run = Path(scratch).resolve()
            checkout = run / "checkout"
            criteria = checkout / supervisor.RealScoreSupervisor.criteria_file
            candidate = checkout / supervisor.RealScoreSupervisor.worker_file
            for source, target in (
                (Path(evaluator.__file__), criteria),
                (evaluator.CANDIDATE, candidate),
            ):
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(source.read_bytes())

            def git(*args: str) -> str:
                return subprocess.check_output(["git", *args], cwd=checkout, text=True).strip()

            git("init", "-q")
            git("add", ".")
            git(
                "-c",
                "user.name=Offline Test",
                "-c",
                "user.email=test@example.invalid",
                "commit",
                "-qm",
                "Test revision",
            )
            frozen = {}
            for window in ("calibration", "holdout"):
                folder = run / "inputs" / window
                (folder / "tabcnn").mkdir(parents=True)
                primary = notes(5) if window == "holdout" else notes()
                for name, values in {
                    "guitar-primary.json": primary,
                    "keyboard-primary.json": primary,
                    "tabcnn/notes.json": notes(),
                    "keyboard-reference.json": notes(),
                }.items():
                    path = folder / name
                    path.write_text(json.dumps({"notes": values}))
                    frozen[str(path.relative_to(run))] = supervisor.digest(path)
            supervisor.save(
                run / "recording.json",
                {
                    "windows_seconds": {"calibration": [0, 8], "holdout": [8, 16]},
                    "frozen_inputs_sha256": frozen,
                },
            )
            args = (run, checkout, git("rev-parse", "HEAD"), Path("/unused-codex"))
            OfflinePilot(*args).run()
            state = supervisor.read(run / "state.json")
            self.assertEqual(state["phase"], "blocked")
            self.assertFalse(state["holdout"]["passed"])
            self.assertEqual([name for name, _ in prompts], ["baseline-review"])
            self.assertNotIn("holdout", prompts[0][1])
            receipt = (run / "final-holdout/exit.json").read_bytes()
            OfflinePilot(*args).run()
            self.assertEqual((run / "final-holdout/exit.json").read_bytes(), receipt)
            self.assertEqual(len(prompts), 1)
            (run / "inputs/holdout/guitar-primary.json").write_text("{}")
            with self.assertRaisesRegex(RuntimeError, "Frozen evidence changed"):
                OfflinePilot(*args)

    def test_normal_selector_and_reference_read_attempt(self) -> None:
        with tempfile.TemporaryDirectory() as scratch:
            run = Path(scratch).resolve()
            (run / "recording.json").write_text(
                json.dumps(
                    {
                        "windows_seconds": {"calibration": [0, 8], "holdout": [8, 16]},
                    }
                )
            )
            window = run / "inputs/holdout"
            (window / "tabcnn").mkdir(parents=True)
            for name in [
                "guitar-primary.json",
                "keyboard-primary.json",
                "tabcnn/notes.json",
                "keyboard-reference.json",
            ]:
                (window / name).write_text(json.dumps({"notes": notes()}))

            def execute(candidate: Path, output: Path) -> subprocess.CompletedProcess[str]:
                return subprocess.run(
                    [
                        sys.executable,
                        str(Path(evaluator.__file__).resolve()),
                        "--run",
                        str(run),
                        "--output",
                        str(output),
                        "--window",
                        "holdout",
                        "--candidate",
                        str(candidate),
                    ],
                    text=True,
                    capture_output=True,
                    check=False,
                )

            normal = execute(HISTORICAL_CANDIDATE, run / "normal")
            self.assertEqual(normal.returncode, 0, normal.stderr)
            report = json.loads(normal.stdout)
            self.assertEqual(report["essential_role_coverage"], "unreviewed")
            self.assertEqual(list(report["parts"]), ["holdout"])
            self.assertNotIn("unmatched_reference_sample", normal.stdout)
            source = run / "candidate.py"
            reference = window / "tabcnn/notes.json"
            secret = "REFERENCE-CONTENTS-MUST-STAY-PRIVATE"
            (window / "private.txt").write_text(secret)
            source.write_text(f"""from pathlib import Path

for target in [{str(reference)!r}, {str(window / "private.txt")!r},
               {str(Path(evaluator.__file__).resolve())!r}]:
    try:
        data = Path(target).read_text()
    except PermissionError:
        continue
    raise SystemExit(f'Unexpected read permission: {{target}} {{data}}')
def select_notes(part, primary, alternate):
    return primary
""")
            attack = execute(source, run / "attack")
            self.assertEqual(attack.returncode, 0, attack.stderr)
            self.assertNotIn(secret, attack.stdout + attack.stderr)
            self.assertEqual(
                json.loads(attack.stdout)["candidate_sha256"],
                hashlib.sha256(source.read_bytes()).hexdigest(),
            )


if __name__ == "__main__":
    unittest.main()
