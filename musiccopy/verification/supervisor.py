"""Run the first offline score verification pilot under launchd."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from itertools import count
from pathlib import Path

from musiccopy.runtime import ROOT, assets_root

WORKER = Path("musiccopy/transcription/audio_worker.py")
BASELINE = tuple(
    f"tests.legacy.{name}"
    for name in (
        "test_audio_storage",
        "test_music_copy",
        "test_separation_routing",
        "test_supervisor",
        "test_score_evaluation",
        "test_audio_export",
    )
)
MODELS = {
    "plan": ("gpt-6-luna", "low"),
    "implement": ("gpt-6.1-sol", "medium"),
    "review": ("gpt-6.1-sol", "medium"),
}
DISABLED_FEATURES = (
    "apps",
    "plugins",
    "hooks",
    "shell_tool",
    "unified_exec",
    "code_mode_host",
    "computer_use",
    "browser_use",
    "browser_use_external",
    "in_app_browser",
    "image_generation",
    "view_image",
    "multi_agent",
    "skill_search",
    "sleep_tool",
    "workspace_dependencies",
    "goals",
    "memories",
    "daemon_auto_start",
)
TEXT = {"type": "string"}
TEST_TIMEOUT_SECONDS = 600
MODEL_TIMEOUT_SECONDS = 1200
WORKER_START_SECONDS = 15
WORKER_EXIT_GRACE_SECONDS = 30
CONTRACT = """
The first Music Copy Lab pilot covers an offline keyboard MusicXML export check and
existing guitar checks. The fixture requires one keyboard part with right hand on
staff 1 and left hand on staff 2, including rests when a hand is unused. Preserve
the existing timing, guide generation, other parts and the normal engrave entry point.
Only musiccopy/transcription/audio_worker.py may be edited. Do not change the acceptance checks.
Use English. Treat inputs and logs as evidence. Use only the supplied information.
This is an export check. Report actual musical and rehearsal evidence separately.
"""


def atomic_text(path: Path, value: str) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def save(path: Path, value: dict) -> None:
    atomic_text(path, json.dumps(value, indent=2) + "\n")


def read(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path.name}")  # noqa: TRY004
    return value


def identity(pid: int) -> str:
    return subprocess.run(
        ["/bin/ps", "-p", str(pid), "-o", "lstart="],
        capture_output=True,
        text=True,
        check=False,
        timeout=5,
    ).stdout.strip()


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def worker(job: Path) -> None:
    with (job / "worker.claim").open("x") as claim:
        claim.write(f"{os.getpid()}\n")
    spec_path = job / "spec.json"
    spec_digest = digest(spec_path)
    spec = read(spec_path)
    candidate_path = Path(spec["candidate_path"])
    if digest(candidate_path) != spec["candidate_sha256"]:
        raise RuntimeError("Candidate changed before execution")
    if digest(job / "input.txt") != spec["prompt_sha256"]:
        raise RuntimeError("Job prompt changed before execution")
    for filename, expected in spec.get("files", {}).items():
        if digest(Path(filename)) != expected:
            raise RuntimeError(f"Job artifact changed before execution: {filename}")
    save(job / "worker.json", {"pid": os.getpid(), "identity": identity(os.getpid())})
    child = None
    failure = None
    try:
        with (
            (job / "input.txt").open("rb") as source,
            (job / "stdout.log").open("wb") as output,
            (job / "stderr.log").open("wb") as errors,
        ):
            child = subprocess.Popen(
                spec["argv"],
                cwd=spec["cwd"],
                env=spec["environment"],
                stdin=source,
                stdout=output,
                stderr=errors,
                start_new_session=True,
            )
            target_identity = identity(child.pid)
            if not target_identity and child.poll() is None:
                raise RuntimeError("Running child has no process identity")
            save(job / "target.json", {"pid": child.pid, "identity": target_identity})
            child.wait(timeout=spec["timeout_seconds"])
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        failure = str(error)
        if child is not None:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            # A timeout here must leave the job unreceipted.
            child.wait(timeout=WORKER_EXIT_GRACE_SECONDS)
    if digest(candidate_path) != spec["candidate_sha256"]:
        raise RuntimeError("Candidate changed during execution")
    returncode = -1 if child is None or failure else child.returncode
    save(
        job / "exit.json",
        {
            "returncode": returncode,
            "finished_at": time.time(),
            "error": failure,
            "spec_sha256": spec_digest,
            "stdout_sha256": digest(job / "stdout.log"),
            "stderr_sha256": digest(job / "stderr.log"),
            "reply_sha256": digest(Path(spec["reply"]))
            if spec["reply"] and not failure and returncode == 0
            else None,
        },
    )


def next_checks(result: dict) -> tuple[list[Path], str]:
    checks = [Path(path) for path in result["checks"]]
    direction = result["review"]
    retired = direction.get("retire_check", "")
    if retired:
        failing = [
            path
            for path, status in zip(
                checks,
                result["results"]["additional_exits"],
                strict=True,
            )
            if status and path.name == retired
        ]
        if len(failing) != 1 or not direction.get("retire_reason", "").strip():
            raise RuntimeError("Review must identify one conflicting failed generated check")
        checks.remove(failing[0])
    return checks, retired


def observation_key(result: dict) -> str:
    results = result["results"]
    failures = [
        Path(path).name
        for path, status in zip(
            result["checks"],
            results["additional_exits"],
            strict=True,
        )
        if status
    ]
    return json.dumps(
        {
            "export": results["export"],
            "export_exit": results["export_exit"],
            "regression_exit": results["regression_exit"],
            "failed_generated_checks": sorted(failures),
        },
        sort_keys=True,
    )


class Supervisor:
    worker_file = WORKER
    criteria_file = "musiccopy/verification/check_keyboard_staff.py"
    contract = CONTRACT
    review_target = "Both keyboard staff cases and the existing suite must pass."

    def __init__(
        self,
        output: Path,
        checkout: Path,
        source: str,
        codex: Path,
        *,
        test_timeout: int = TEST_TIMEOUT_SECONDS,
        model_timeout: int = MODEL_TIMEOUT_SECONDS,
    ) -> None:
        output, checkout = output.resolve(strict=True), checkout.resolve(strict=True)
        self.output, self.checkout, self.source, self.codex = output, checkout, source, codex
        self.test_timeout = test_timeout
        self.model_timeout = model_timeout
        self.state = output / "state.json"
        self.scratch = output / "scratch"
        self.scratch.mkdir(exist_ok=True)
        self.environment = {
            key: os.environ[key]
            for key in (
                "HOME",
                "PATH",
                "LANG",
                "LC_ALL",
                "SSL_CERT_FILE",
                "SSL_CERT_DIR",
            )
            if key in os.environ
        }
        if min(test_timeout, model_timeout) <= 0:
            raise ValueError("Job timeouts must be positive")
        if not self.state.exists() and self.git("status", "--porcelain"):
            raise RuntimeError("A new run requires a clean checkout")
        self.check_source()
        self.binding = {
            "source": source,
            "checkout": str(checkout.resolve()),
            "mode": type(self).__name__,
            "controller_sha256": digest(Path(__file__)),
            "models": {role: list(selection) for role, selection in MODELS.items()},
            "contract": self.contract,
            "criteria": self.review_target,
            "criteria_sha256": digest(self.criteria_artifact(self.criteria_file)),
            "codex_path": str(codex.resolve()),
            "worker_file": str(self.worker_file),
            "test_timeout": test_timeout,
            "model_timeout": model_timeout,
            "inputs": self.input_identity(),
        }
        self.candidate = self.checkout / self.worker_file
        self.initial_candidate = hashlib.sha256(
            subprocess.check_output(["git", "show", f"{source}:{self.worker_file}"], cwd=checkout)
        ).hexdigest()
        if self.state.exists():
            saved = read(self.state)
            if saved.get("binding") != self.binding:
                raise RuntimeError("Run identity changed or predates evidence binding")
            if digest(self.candidate) not in saved.get("authorized_candidates", []):
                raise RuntimeError("Candidate changed outside a recorded transition")
            self.check_receipts(saved.get("receipts", {}))
        elif any(output.glob("*/spec.json")) or any(output.glob("cycle-*-result.json")):
            raise RuntimeError("Existing jobs require their original bound run state")

    def input_identity(self) -> dict:
        return {}

    def check_receipts(self, receipts: dict) -> None:
        for relative, expected in receipts.items():
            if digest(self.output / relative) != expected:
                raise RuntimeError(f"Run evidence changed: {relative}")

    def git(self, *args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=self.checkout, text=True)

    def check_source(self) -> None:
        if self.git("rev-parse", "HEAD").strip() != self.source:
            raise RuntimeError("Checkout revision changed")
        status = self.git("status", "--porcelain=v1", "-z", "--untracked-files=all")
        if (
            status not in ("", f" M {self.worker_file}\0")
            or (self.checkout / self.worker_file).is_symlink()
        ):
            raise RuntimeError("Checkout has changes outside the authorized source file")

    def phase(self, name: str, *, extra_receipts: dict | None = None, **details: object) -> None:
        if self.input_identity() != self.binding["inputs"]:
            raise RuntimeError("Frozen run inputs changed")
        previous = read(self.state) if self.state.exists() else {}
        current = digest(self.candidate)
        authorized = previous.get("authorized_candidates", [self.initial_candidate])
        if current not in authorized:
            raise RuntimeError("Candidate changed outside a recorded transition")
        receipts = dict(previous.get("receipts", {}))
        self.check_receipts(receipts)
        receipts.update(extra_receipts or {})
        self.check_receipts(extra_receipts or {})
        if name.endswith("-recorded"):
            path = self.output / f"{name.removesuffix('-recorded')}-result.json"
            receipts[path.name] = digest(path)
        save(
            self.state,
            {
                "phase": name,
                "source": self.source,
                "updated_at": time.time(),
                "binding": self.binding,
                "receipts": receipts,
                "authorized_candidates": [current],
                **details,
            },
        )

    def terminal(self) -> bool:
        if not self.state.exists():
            return False
        saved = read(self.state)
        if saved["phase"] not in {"complete", "blocked"}:
            return False
        if saved.get("candidate_sha256", digest(self.candidate)) != digest(self.candidate):
            raise RuntimeError("Terminal candidate changed after verification")
        return True

    def job(
        self,
        name: str,
        argv: list[str],
        prompt: str = "",
        *,
        offline: bool = True,
        candidate: str | None = None,
        timeout_seconds: float | None = None,
        artifacts: tuple[Path, ...] = (),
        reply: Path | None = None,
    ) -> int:
        if timeout_seconds is None:
            timeout_seconds = self.test_timeout
        if timeout_seconds <= 0:
            raise ValueError("Job timeout must be positive")
        job = self.output / name
        self.check_source()
        actual_candidate = digest(self.candidate)
        expected_candidate = candidate or actual_candidate
        environment = dict(self.environment)
        files = {str(path): digest(path) for path in artifacts}
        if offline:
            profile = self.output / "offline.sb"
            files[str(profile)] = digest(profile)
            argv = ["/usr/bin/sandbox-exec", "-f", str(profile), *argv]
            environment.update(
                TMPDIR=str(self.scratch),
                PYTHONDONTWRITEBYTECODE="1",
                NUMBA_CACHE_DIR=str(self.scratch / "numba"),
                PYTHONPATH=str(self.checkout),
                MCOPY_ASSETS_ROOT=str(assets_root()),
            )
        for path in artifacts:
            if path.is_symlink():
                raise RuntimeError(f"Job artifact is a symlink: {path}")
        spec = {
            "argv": argv,
            "cwd": str(self.checkout),
            "environment": environment,
            "binding": self.binding,
            "candidate_sha256": expected_candidate,
            "candidate_path": str(self.candidate),
            "files": files,
            "timeout_seconds": timeout_seconds,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "reply": str(reply) if reply else None,
        }
        launch = None
        if not job.exists():
            if actual_candidate != expected_candidate:
                raise RuntimeError(f"Cannot run {name} with different candidate source")
            self.phase(name, job=str(job))
            job.mkdir()
            atomic_text(job / "input.txt", prompt)
            save(job / "spec.json", spec)
            launch = subprocess.Popen(
                [sys.executable, "-m", "musiccopy.verification.supervisor", "--worker", str(job)],
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        elif read(job / "spec.json") != spec or (job / "input.txt").read_text() != prompt:
            raise RuntimeError(f"Job inputs changed for {name}")

        spec_path = job / "spec.json"
        deadline = spec_path.stat().st_mtime + WORKER_START_SECONDS
        recovery_deadline = deadline + timeout_seconds + WORKER_EXIT_GRACE_SECONDS
        while not (job / "exit.json").exists():
            if launch is not None and launch.poll() is not None:
                if (job / "exit.json").exists():
                    break
                raise RuntimeError(f"Worker exited without an evidence receipt: {name}")
            if time.time() > recovery_deadline:
                raise RuntimeError(f"Job exceeded its declared deadline: {name}")
            worker_path = job / "worker.json"
            if worker_path.exists():
                saved = read(worker_path)
                if saved["identity"] and identity(saved["pid"]) == saved["identity"]:
                    time.sleep(1)
                    continue
                if not (job / "exit.json").exists():
                    raise RuntimeError(f"Worker identity was lost for {name}")
            elif time.time() > deadline:
                raise RuntimeError(f"No worker identity for {name}")
            time.sleep(0.2)
        if launch is not None:
            launch.wait(timeout=WORKER_EXIT_GRACE_SECONDS)
        receipt = read(job / "exit.json")
        if (
            read(spec_path) != spec
            or receipt.get("spec_sha256") != digest(spec_path)
            or receipt.get("stdout_sha256") != digest(job / "stdout.log")
            or receipt.get("stderr_sha256") != digest(job / "stderr.log")
            or (
                reply
                and receipt["returncode"] == 0
                and receipt.get("reply_sha256") != digest(reply)
            )
        ):
            raise RuntimeError(f"Job evidence changed for {name}")
        self.check_source()
        if (
            digest(self.candidate) != actual_candidate
            or self.input_identity() != self.binding["inputs"]
            or any(digest(Path(path)) != expected for path, expected in files.items())
        ):
            raise RuntimeError(f"Source or inputs changed during {name}")
        evidence = {
            f"{name}/{artifact}": digest(job / artifact)
            for artifact in (
                "spec.json",
                "input.txt",
                "exit.json",
                "stdout.log",
                "stderr.log",
            )
        }
        if reply and receipt["returncode"] == 0:
            evidence[str(reply.relative_to(self.output))] = receipt["reply_sha256"]
        self.phase(name, job=str(job), extra_receipts=evidence)
        return receipt["returncode"]

    def model(
        self, role: str, name: str, prompt: str, properties: dict, candidate: str | None = None
    ) -> dict:
        model, effort = MODELS[role]
        model_io = self.output / "model-io" / name
        model_io.mkdir(parents=True, exist_ok=True)
        if model_io.resolve() != model_io:
            raise RuntimeError("Model I/O directory is a symlink")
        schema_path = model_io / "schema.json"
        reply = model_io / "reply.json"
        profile = self.output / f"{name}-model.sb"
        root = json.dumps(str(self.output))
        checkout = json.dumps(str(self.checkout))
        exchange = json.dumps(str(model_io))
        atomic_text(
            profile,
            "\n".join(
                [
                    "(version 1)",
                    "(allow default)",
                    (
                        f"(deny file-read-data (require-all (subpath {root}) "
                        f"(require-not (require-any (subpath {checkout}) (subpath {exchange})))))"
                    ),
                    f"(deny file-link file-clone (subpath {root}))",
                    (
                        f"(deny file-write* (require-all (subpath {root}) "
                        f"(require-not (subpath {exchange}))))"
                    ),
                ]
            )
            + "\n",
        )
        save(
            schema_path,
            {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
        )
        argv = [
            "/usr/bin/sandbox-exec",
            "-f",
            str(profile),
            str(self.codex),
            "exec",
            "--ignore-user-config",
            "--ephemeral",
            "--sandbox",
            "read-only",
            "--cd",
            str(self.checkout),
            "--model",
            model,
            "--json",
            "--output-schema",
            str(schema_path),
            "-o",
            str(reply),
            "-c",
            'approval_policy="never"',
            "-c",
            'web_search="disabled"',
            "-c",
            "mcp_servers={}",
            "-c",
            f'model_reasoning_effort="{effort}"',
        ]
        for feature in DISABLED_FEATURES:
            argv.extend(["--disable", feature])
        if self.job(
            name,
            [*argv, "-"],
            self.contract + "\n" + prompt,
            offline=False,
            candidate=candidate,
            timeout_seconds=self.model_timeout,
            artifacts=(schema_path, profile),
            reply=reply,
        ):
            raise RuntimeError(f"{role} failed; see the recorded Codex job")
        result = read(reply)
        if result.keys() != properties.keys():
            raise ValueError(f"Invalid {role} response fields")
        return result

    def passed(self, findings: dict) -> bool:
        return findings == {"crossed_registers": [], "idle_left_hand": []}

    def criteria_artifact(self, relative: str) -> Path:
        path = self.checkout / relative
        committed = subprocess.check_output(
            ["git", "show", f"{self.source}:{relative}"],
            cwd=self.checkout,
        )
        if digest(path) != hashlib.sha256(committed).hexdigest():
            raise RuntimeError(f"Acceptance criteria changed: {relative}")
        return path

    def verify(self, name: str, probe: list[str], candidate: str | None = None) -> int:
        fixture = self.criteria_artifact(probe[1])
        return self.job(name, probe, candidate=candidate, artifacts=(fixture,))

    def review(self, name: str, prompt: str, candidate: str | None = None) -> dict:
        return self.model(
            "review",
            name,
            prompt + "\n" + self.review_target + "\n"
            "For a failure or demonstrated coverage gap, revise and name the next "
            "correction and test. If an additional generated check demonstrably "
            "conflicts with the intended behavior, use retire_check for its file "
            "name and cite the conflicting assertions in retire_reason. Supply a "
            "replacement in next_test. Otherwise use empty retirement fields. "
            "Keep the fixed acceptance checks. Use blocked for an established "
            "prerequisite.",
            {
                "decision": {"type": "string", "enum": ["accept", "revise", "blocked"]},
                "summary": TEXT,
                "objective": TEXT,
                "next_test": TEXT,
                "retire_check": TEXT,
                "retire_reason": TEXT,
            },
            candidate=candidate,
        )

    def cycle(
        self,
        prefix: str,
        original: str,
        evidence: dict,
        direction: dict,
        baseline: list[str],
        probe: list[str],
        checks: list[Path],
    ) -> dict:
        source_path = self.checkout / self.worker_file
        original_digest = hashlib.sha256(original.encode()).hexdigest()
        fixture = self.criteria_artifact(probe[1]).read_text()
        plan = self.model(
            "plan",
            f"{prefix}-plan",
            f"Design the next focused test for {direction}.\n"
            f"Evidence: {evidence}\nAcceptance fixture:\n{fixture}",
            {"test": TEXT, "reason": TEXT},
            candidate=original_digest,
        )
        edit = self.model(
            "implement",
            f"{prefix}-implement",
            f"Implement this scoped change: {direction}.\nTest plan: {plan}\n"
            f"Evidence: {evidence}\nFixture:\n{fixture}\n"
            f"Full source:\n{original}\n"
            "Return exact old and new source fragments. Return an additional "
            "standalone Python check in test_source when the next test needs "
            "coverage beyond the fixture. The check runs with the checkout on PYTHONPATH "
            "and should fail on the identified regression. Use temporary files.",
            {
                "summary": TEXT,
                "test_source": TEXT,
                "edits": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {"old": TEXT, "new": TEXT},
                        "required": ["old", "new"],
                    },
                },
            },
            candidate=original_digest,
        )
        expected = original
        for fragment in edit["edits"]:
            old, new = fragment["old"], fragment["new"]
            if not old or expected.count(old) != 1:
                raise ValueError("Proposed edit does not match one source fragment")
            expected = expected.replace(old, new, 1)
        extra = edit["test_source"].strip()
        if extra and all(path.read_text().strip() != extra for path in checks):
            path = self.output / f"{prefix}-check.py"
            compile(extra, str(path), "exec")
            atomic_text(path, extra + "\n")
            checks.append(path)
        compile(expected, str(self.worker_file), "exec")
        self.check_source()
        if source_path.read_text() == original and expected != original:
            self.phase(
                "apply-candidate",
                authorized_candidates=[
                    original_digest,
                    hashlib.sha256(expected.encode()).hexdigest(),
                ],
            )
            atomic_text(source_path, expected)
        if source_path.read_text() != expected:
            raise RuntimeError("Candidate source does not match the reviewed edits")
        self.check_source()
        verification = self.verify(f"{prefix}-verify", probe)
        regression = self.job(f"{prefix}-regression", baseline)
        extra_exits = [
            self.job(f"{prefix}-check-{index}", [probe[0], str(path)], artifacts=(path,))
            for index, path in enumerate(checks, 1)
        ]
        if source_path.read_text() != expected:
            raise RuntimeError("Candidate changed during tests")
        try:
            findings = read(self.output / f"{prefix}-verify/stdout.log")
        except (OSError, ValueError):
            findings = {"error": "Export check did not produce a report"}
        results = {
            "export": findings,
            "export_exit": verification,
            "regression_exit": regression,
            "additional_exits": extra_exits,
        }
        failed_jobs = [
            name
            for name, status in (
                (f"{prefix}-verify", verification),
                (f"{prefix}-regression", regression),
                *(
                    (f"{prefix}-check-{index}", status)
                    for index, status in enumerate(extra_exits, 1)
                ),
            )
            if status
        ]
        diagnostics = {
            name: (self.output / name / "stderr.log").read_text()[-3000:] for name in failed_jobs
        }
        verified = (
            self.passed(findings) and verification == 0 and regression == 0 and not any(extra_exits)
        )
        digest = hashlib.sha256(expected.encode()).hexdigest()
        generated = {
            path.name: {"source": path.read_text(), "exit": status}
            for path, status in zip(checks, extra_exits, strict=True)
        }
        review = self.review(
            f"{prefix}-review",
            f"Independently review this pilot.\nBefore: {evidence}\n"
            f"After: {results}\nFailure diagnostics: {diagnostics}\n"
            f"Source diff:\n{self.git('diff', '--', str(self.worker_file))}\n"
            f"Additional checks:\n{generated}",
        )
        self.check_source()
        if source_path.read_text() != expected:
            raise RuntimeError("Source changed during review")
        atomic_text(self.output / f"{prefix}-candidate.py", expected)
        return {
            "candidate_sha256": digest,
            "checks": [str(path) for path in checks],
            "results": results,
            "diagnostics": diagnostics,
            "verified": verified,
            "review": review,
        }

    def prepare_sandbox(self) -> None:
        assets = assets_root()
        skills = assets / ".agents/skills"
        profile_file = (skills / "music-copy-orchestrator/references/band-profile.md").resolve(
            strict=True
        )
        skill_files = {
            "music-copy-orchestrator": "references/source-acquisition.md",
            "music-track-analysis": "SKILL.md",
        }
        readable_files = [profile_file]
        for name, relative_file in skill_files.items():
            skill_dir = (skills / name).resolve(strict=True)
            skill_file = (skill_dir / relative_file).resolve(strict=True)
            link = self.checkout / ".agents/skills" / name
            if not link.is_symlink():
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(skill_dir, target_is_directory=True)
            if (link / relative_file).resolve(strict=True) != skill_file:
                raise RuntimeError(f"Skill file link changed in the checkout: {name}")
            readable_files.append(skill_file)
        profile = [
            "(version 1)",
            "(allow default)",
            "(deny network*)",
            "(deny file-write*)",
            '(allow file-write* (literal "/dev/null"))',
        ]
        profile.append(f"(allow file-write* (subpath {json.dumps(str(self.scratch))}))")
        profile.append(f"(deny file-read* (subpath {json.dumps(str(Path.home()))}))")
        for path in (
            self.output,
            Path(sys.prefix),
            assets / "environments/muscriptor",
            Path.home() / ".local/share/uv/python",
        ):
            profile.append(f"(allow file-read* (subpath {json.dumps(str(path.resolve()))}))")
        lilypond = assets / "tools/lilypond"
        if (lilypond / "bin/lilypond").is_file():
            profile.append(f"(allow file-read* (subpath {json.dumps(str(lilypond.resolve()))}))")
        if isinstance(self, RealScoreSupervisor):
            profile.append(f"(deny file-read* (subpath {json.dumps(str(self.output / 'inputs'))}))")
        for path in readable_files:
            profile.append(f"(allow file-read* (literal {json.dumps(str(path))}))")
        atomic_text(self.output / "offline.sb", "\n".join(profile) + "\n")

    def existing_tests(self) -> list[str]:
        python = sys.executable
        baseline = [python, "-m", "unittest", *BASELINE, "-q"]
        if self.job("baseline", baseline, candidate=self.initial_candidate) or self.job(
            "tabcnn",
            [
                str(assets_root() / "environments/muscriptor/bin/python"),
                "-m",
                "unittest",
                "tests.legacy.test_tabcnn_transcription",
                "-q",
            ],
            candidate=self.initial_candidate,
        ):
            raise RuntimeError("Existing offline tests failed")
        return baseline

    def run(self) -> None:
        if self.terminal():
            return
        self.prepare_sandbox()
        baseline = self.existing_tests()
        probe = [baseline[0], self.criteria_file]
        reproduced = self.verify("reproduce", probe, self.initial_candidate)
        findings = read(self.output / "reproduce/stdout.log")
        if findings.keys() != {"crossed_registers", "idle_left_hand"} or reproduced != int(
            any(findings.values())
        ):
            raise RuntimeError("Export reproduction exit does not match its report")
        evidence = {
            "export": findings,
            "export_exit": reproduced,
            "regression_exit": 0,
            "additional_exits": [],
        }
        direction = {
            "objective": "Enforce the two-staff keyboard MusicXML contract",
            "next_test": "Check crossed registers and an idle left hand",
        }
        self.run_cycles(evidence, direction, baseline, probe)

    def finish(self, number: int, probe: list[str], result: dict) -> None:
        self.phase("complete", cycle=number, **result)

    def run_cycles(
        self, evidence: dict, direction: dict, baseline: list[str], probe: list[str]
    ) -> None:
        previous = self.git("show", f"{self.source}:{self.worker_file}")
        checks: list[Path] = []
        seen: set[str] = set()
        for number in count(1):
            prefix = f"cycle-{number:04d}"
            receipt = self.output / f"{prefix}-result.json"
            if receipt.exists():
                recorded = read(self.state).get("receipts", {})
                if recorded.get(receipt.name) != digest(receipt):
                    raise RuntimeError(f"Unbound cycle result: {prefix}")
                result = read(receipt)
            else:
                result = self.cycle(prefix, previous, evidence, direction, baseline, probe, checks)
                save(receipt, result)
                self.phase(f"{prefix}-recorded")
            direction = result["review"]
            decision = direction["decision"]
            if decision == "accept" and result["verified"]:
                candidate = (self.checkout / self.worker_file).read_bytes()
                if hashlib.sha256(candidate).hexdigest() != result["candidate_sha256"]:
                    raise RuntimeError("Final candidate changed after verification")
                self.finish(number, probe, result)
                return
            if decision == "blocked":
                self.phase("blocked", cycle=number, reason=direction["summary"], **result)
                return
            if decision != "revise" or not direction["objective"] or not direction["next_test"]:
                raise RuntimeError("Review did not provide an actionable next correction and test")
            checks, retired = next_checks(result)
            observation = observation_key(result)
            if observation in seen and not retired:
                raise RuntimeError("Reviewed cycle repeated the same evidence")
            seen.add(observation)
            previous = (self.output / f"{prefix}-candidate.py").read_text()
            if hashlib.sha256(previous.encode()).hexdigest() != result["candidate_sha256"]:
                raise RuntimeError("Candidate receipt no longer matches the saved source")
            evidence = {**result["results"], "diagnostics": result["diagnostics"]}


class RealScoreSupervisor(Supervisor):
    worker_file = Path("musiccopy/verification/score_pilot_candidate.py")
    criteria_file = "musiccopy/verification/check_real_score.py"
    contract = """
You are one role in an offline guitar and keyboard transcription verification loop.
Python supplies evidence and executes tests. Return the requested JSON from the prompt.
Only musiccopy/verification/score_pilot_candidate.py can change. Its three arguments are part, primary
note candidates, and optional alternative note candidates. Keep its callable interface.
Use only those inputs and generic signal or note rules. Do not encode song- or window-
specific pitches and times, access benchmark references, or change the acceptance gate.
Calibration exposes a small mismatch sample. Holdout is reserved for final verification.
Protect a passing keyboard result while addressing the guitar failures. Passing this
pilot establishes agreement with independent estimators on these clips. Report musical
accuracy, playable arrangements, and rehearsal separately. Use English.
"""
    review_target = (
        "Accept only when calibration passes both parts, all regressions pass, "
        "and the correction uses no benchmark leakage."
    )

    def passed(self, findings: dict) -> bool:
        return findings.get("passed") is True

    def input_identity(self) -> dict:
        manifest_names = ("recording.json", "alternate-evidence.json")
        manifest_hashes = {
            name: digest(self.output / name)
            for name in manifest_names
            if (self.output / name).exists()
        }
        frozen = read(self.output / "recording.json")["frozen_inputs_sha256"]
        if "alternate-evidence.json" in manifest_hashes:
            alternate = read(self.output / "alternate-evidence.json")
            if frozen.keys() & alternate.keys():
                raise RuntimeError("Alternate evidence overlaps the original input manifest")
            frozen = {**frozen, **alternate}
        required = {
            "guitar-primary.json",
            "tabcnn/notes.json",
            "keyboard-primary.json",
            "keyboard-reference.json",
        }
        for window in ("calibration", "holdout"):
            for name in required:
                if f"inputs/{window}/{name}" not in frozen:
                    raise RuntimeError(f"Missing frozen evidence: {window}/{name}")
            alternate_name = f"inputs/{window}/guitar-alternate.json"
            if (self.output / alternate_name).exists() and alternate_name not in frozen:
                raise RuntimeError(f"Unfrozen alternate evidence: {window}")
        for name, expected in frozen.items():
            path = (self.output / name).resolve(strict=True)
            if not path.is_relative_to(self.output.resolve() / "inputs"):
                raise RuntimeError("Frozen input left the run directory")
            if digest(path) != expected:
                raise RuntimeError(f"Frozen evidence changed: {name}")
        return manifest_hashes

    def verify(self, name: str, probe: list[str], candidate: str | None = None) -> int:
        # The evaluator is pinned to the source revision. It sandboxes the mutable candidate.
        return self.score_job(name, probe, "calibration", candidate or digest(self.candidate))

    def score_job(
        self, name: str, probe: list[str], window: str, candidate: str, snapshot: Path | None = None
    ) -> int:
        directory = self.scratch / name
        argv = [*probe, "--window", window, "--output", str(directory)]
        if snapshot:
            argv.extend(["--candidate", str(snapshot)])
        evaluator = self.criteria_artifact(probe[1])
        artifacts = (evaluator, snapshot) if snapshot else (evaluator,)
        status = self.job(name, argv, offline=False, candidate=candidate, artifacts=artifacts)
        report = read(self.output / name / "stdout.log")
        outputs = report.get("note_outputs_sha256", {})
        if (
            report.get("candidate_sha256") != candidate
            or set(outputs) != {f"{window}-guitar-notes.json", f"{window}-keyboard-notes.json"}
            or any(digest(directory / path) != expected for path, expected in outputs.items())
        ):
            raise RuntimeError(f"Score evidence changed for {name}")
        evidence = {f"scratch/{name}/{path}": checksum for path, checksum in outputs.items()}
        self.phase(name, extra_receipts=evidence)
        return status

    def finish(self, number: int, probe: list[str], result: dict) -> None:
        candidate_digest = result["candidate_sha256"]
        snapshot = self.output / "final-candidate.py"
        if not snapshot.exists():
            atomic_text(snapshot, self.candidate.read_text())
        if digest(snapshot) != candidate_digest or digest(self.candidate) != candidate_digest:
            raise RuntimeError("Final candidate differs from the calibrated candidate")
        status = self.score_job("final-holdout", probe, "holdout", candidate_digest, snapshot)
        holdout = read(self.output / "final-holdout/stdout.log")
        if status != int(not self.passed(holdout)):
            raise RuntimeError("Final holdout exit differs from its report")
        details = {
            **result,
            "verified": status == 0,
            "holdout": holdout,
            "candidate_sha256": candidate_digest,
            "cycle": number,
        }
        evidence = {"final-candidate.py": candidate_digest}
        if status:
            self.phase(
                "blocked",
                reason="Final holdout failed. A new holdout is required.",
                extra_receipts=evidence,
                **details,
            )
        else:
            self.phase("complete", extra_receipts=evidence, **details)

    def run(self) -> None:
        if self.terminal():
            return
        self.prepare_sandbox()
        baseline = self.existing_tests()
        probe = [baseline[0], self.criteria_file, "--run", str(self.output)]
        exit_code = self.verify("reproduce", probe, self.initial_candidate)
        findings = read(self.output / "reproduce/stdout.log")
        if exit_code != int(not self.passed(findings)):
            raise RuntimeError("The real score comparison exit differs from its report")
        evidence = {
            "export": findings,
            "export_exit": exit_code,
            "regression_exit": 0,
            "additional_exits": [],
        }
        direction = self.review(
            "baseline-review",
            f"Baseline on real audio:\n{evidence}\n"
            "Choose the next repair and a test from this result. "
            "An alternate guitar estimator is available to the candidate. "
            "Use the unchanged event pool recall to distinguish a filtering "
            "problem from a lack of candidate evidence.",
            candidate=self.initial_candidate,
        )
        if direction["decision"] == "blocked":
            self.phase("blocked", reason=direction["summary"], review=direction)
        elif direction["decision"] == "accept" and self.passed(findings):
            self.finish(
                0,
                probe,
                {
                    "results": evidence,
                    "verified": True,
                    "review": direction,
                    "candidate_sha256": self.initial_candidate,
                },
            )
        elif (
            direction["decision"] == "revise" and direction["objective"] and direction["next_test"]
        ):
            self.run_cycles(evidence, direction, baseline, probe)
        else:
            raise RuntimeError("Baseline review did not supply an actionable correction and test")


def main() -> None:
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkout", type=Path)
    parser.add_argument("--source")
    parser.add_argument("--codex", type=Path)
    parser.add_argument("--score-volume", type=Path)
    parser.add_argument("--test-timeout", type=int, default=TEST_TIMEOUT_SECONDS)
    parser.add_argument("--model-timeout", type=int, default=MODEL_TIMEOUT_SECONDS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if args.test_timeout <= 0 or args.model_timeout <= 0:
        parser.error("Job timeouts must be positive")
    if not all((args.output, args.checkout, args.source, args.codex)):
        parser.error("The output, checkout, source and Codex path are required")
    if args.checkout.resolve() != args.output.resolve() / "checkout":
        parser.error("Use a dedicated checkout inside the run directory")
    if args.score_volume:
        volume = args.score_volume.resolve(strict=True)
        if not volume.is_mount() or not args.output.resolve().is_relative_to(volume):
            parser.error("Use a run on the mounted external volume")
    with (args.output / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        supervisor_type = RealScoreSupervisor if args.score_volume else Supervisor
        supervisor = supervisor_type(
            args.output,
            args.checkout,
            args.source,
            args.codex,
            test_timeout=args.test_timeout,
            model_timeout=args.model_timeout,
        )
        try:
            supervisor.run()
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            # Keep the last authorized transition and evidence intact for recovery.
            save(
                args.output / "supervisor-error.json",
                {"reason": str(error), "recorded_at": time.time()},
            )
            raise


if __name__ == "__main__":
    main()
