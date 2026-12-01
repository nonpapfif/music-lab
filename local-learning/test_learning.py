from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import learning

ADAPTER = """
import json
import os
import socket
import sys
import time
from pathlib import Path

request = json.loads(Path(sys.argv[-1]).read_text())
candidate = request['candidate']
if candidate.get('wait'):
    Path('adapter-started').touch()
    time.sleep(candidate['wait'])
if candidate.get('blocked'):
    print(json.dumps({'outcome': 'blocked', 'reason': 'missing_reference'}))
    raise SystemExit(0)
if candidate.get('isolation'):
    assert 'TEST_API_KEY' not in os.environ
    try:
        socket.socket().connect(('127.0.0.1', 9))
    except PermissionError:
        pass
    else:
        raise AssertionError('Network access was available')
    try:
        Path('../outside').touch()
    except PermissionError:
        pass
    else:
        raise AssertionError('Write outside the job was available')
preset = {
    'schema': 'local-benchmark-preset/v1',
    'project': request['project'],
    'benchmark': request['benchmark'],
    'candidate': candidate,
}
Path('preset.json').write_text(json.dumps(preset))
print(json.dumps({
    'outcome': 'evaluated',
    'baseline_score': 0.2,
    'candidate_score': candidate.get('score', 0.3),
    'baseline_metrics': {'accuracy': 0.5},
    'candidate_metrics': {'accuracy': candidate.get('accuracy', 0.5)},
    'artifact': candidate.get('artifact', 'preset.json'),
}))
"""


class LearningTest(unittest.TestCase):
    def setUp(self) -> None:
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name).resolve()
        self.state = self.root / "state"
        adapter = self.root / "adapter.py"
        adapter.write_text(ADAPTER, encoding="utf-8")
        self.request: learning.Json = {
            "id": "candidate-v2",
            "project": "rehearsal",
            "benchmark": "offset",
            "baseline": {"window": 1},
            "candidate": {"window": 2},
            "input": {"version": "split-2026"},
            "evaluation": {
                "evaluator_id": "offset-v1",
                "holdout_id": "dataset-a",
                "min_gain": 0.1,
                "no_regression": ["accuracy"],
            },
            "preset_kind": "benchmark",
            "command": [sys.executable, str(adapter)],
        }

    def status(self) -> learning.Json:
        return learning.read_json(self.state / "status.json")

    def queue(self, request: learning.Json) -> learning.Json:
        return learning.submit(self.state, [request])[0]

    def worker(self, env: dict[str, str] | None = None) -> subprocess.Popen[str]:
        return subprocess.Popen(
            [
                sys.executable,
                str(learning.ROOT / "learning.py"),
                "--state-dir",
                str(self.state),
                "run",
            ],
            stdout=subprocess.PIPE,
            text=True,
            env=env,
        )

    @unittest.skipUnless(learning.SANDBOX.is_file(), "macOS sandbox required")
    def test_acceptance_is_local_and_exact_threshold_is_inclusive(self) -> None:
        self.request["candidate"]["isolation"] = True
        queued = self.queue(self.request)
        alias = dict(self.request, id="renamed")
        self.assertEqual(self.queue(alias)["outcome"], "duplicate")
        self.assertEqual(self.status()["status"], "queued")
        with self.worker(env=dict(os.environ, TEST_API_KEY="should-be-stripped")) as worker:
            output, _ = worker.communicate(timeout=10)
        result = json.loads(output)
        self.assertEqual(result["outcome"], "accepted", result)
        self.assertEqual(result["gain"], 0.1)
        self.assertEqual(result["fingerprint"], queued["fingerprint"])
        artifact = Path(result["artifact"])
        self.assertEqual(artifact.parent, self.state / "presets")
        self.assertEqual(learning.read_json(artifact)["candidate"], self.request["candidate"])
        summary = self.status()
        self.assertEqual(summary["status"], "idle")
        self.assertEqual(summary["counts"]["accepted"], 1)
        self.assertEqual(
            summary["streams"]["rehearsal/offset"]["active_preset"]["artifact"], str(artifact),
        )
        self.assertEqual(learning.run_once(self.state), {"outcome": "idle"})
        self.assertEqual(self.status(), summary)

    @unittest.skipUnless(learning.SANDBOX.is_file(), "macOS sandbox required")
    def test_rejects_regression_and_blocks_reuse_of_holdout(self) -> None:
        regressing = dict(self.request, candidate={"window": 3, "accuracy": 0.49})
        revised = dict(self.request, candidate={"window": 4})
        self.queue(regressing)
        self.queue(revised)
        result = learning.run_once(self.state)
        self.assertEqual(result["reason"], "guardrail_regression")
        self.assertEqual(result["regressions"], ["accuracy"])
        result = learning.run_once(self.state)
        self.assertEqual(result["reason"], "holdout_already_consumed")
        stream = self.status()["streams"]["rehearsal/offset"]
        self.assertEqual(stream["latest_evaluation"]["reason"], "guardrail_regression")
        self.assertIsNone(stream["active_preset"])
        self.assertFalse((self.state / "presets").exists())

    @unittest.skipUnless(learning.SANDBOX.is_file(), "macOS sandbox required")
    def test_blocks_superseded_baseline_and_keeps_its_holdout_unopened(self) -> None:
        self.queue(self.request)
        self.assertEqual(learning.run_once(self.state)["outcome"], "accepted")
        next_request = copy.deepcopy(self.request)
        next_request["candidate"] = {"window": 4}
        next_request["evaluation"]["holdout_id"] = "dataset-b"
        self.queue(next_request)
        self.assertEqual(learning.run_once(self.state)["reason"], "baseline_superseded")
        next_request["baseline"] = self.request["candidate"]
        self.queue(next_request)
        self.assertEqual(learning.run_once(self.state)["outcome"], "accepted")

    @unittest.skipUnless(learning.SANDBOX.is_file(), "macOS sandbox required")
    def test_overlap_and_resource_deferral_keep_holdout_unopened(self) -> None:
        self.request["evaluation"]["holdout_groups"] = ["source-a", "source-b"]
        self.request["evaluation"]["development_groups"] = ["source-exposed-in-development"]
        self.request["candidate"]["accuracy"] = 0.49
        self.queue(self.request)
        self.assertIsNone(learning.next_job(self.state, available=lambda _: False))
        self.assertEqual(learning.read_ledger(self.state)["holdouts"], {})
        self.assertEqual(learning.run_once(self.state)["reason"], "guardrail_regression")
        altered = copy.deepcopy(self.request)
        altered["candidate"] = {"window": 5}
        altered["evaluation"]["holdout_id"] = "new-subset"
        altered["evaluation"]["holdout_groups"] = ["source-c", "source-b"]
        self.queue(altered)
        self.assertEqual(learning.run_once(self.state)["reason"], "holdout_source_groups_reused")
        altered["evaluation"]["holdout_groups"] = ["source-d", "source-exposed-in-development"]
        self.queue(altered)
        self.assertEqual(learning.run_once(self.state)["reason"], "holdout_source_groups_reused")
        self.assertEqual(len(learning.read_ledger(self.state)["holdouts"]["rehearsal/offset"]), 1)

    def test_rejects_unqualified_preset_or_insufficient_gain(self) -> None:
        report = {
            "outcome": "evaluated",
            "baseline_score": 0.2,
            "candidate_score": 0.29,
            "baseline_metrics": {"accuracy": 0.5},
            "candidate_metrics": {"accuracy": 0.5},
            "artifact": "../outside.json",
        }
        result, preset = learning.decide(self.request, report, self.root)
        self.assertEqual(result["reason"], "validation_gain_below_threshold")
        self.assertIsNone(preset)
        report["candidate_score"] = 0.3
        result, preset = learning.decide(self.request, report, self.root)
        self.assertEqual(result["reason"], "invalid_benchmark_preset")
        self.assertIsNone(preset)
        request = dict(self.request, preset_kind=None)
        result, preset = learning.decide(request, report, self.root)
        self.assertEqual(result["reason"], "promotion_not_allowed")
        self.assertIsNone(preset)

    @unittest.skipUnless(learning.SANDBOX.is_file(), "macOS sandbox required")
    def test_concurrent_worker_and_reconciliation_of_completed_evaluator(self) -> None:
        self.request["candidate"]["wait"] = 1.5
        queued = self.queue(self.request)
        marker = self.state / "work" / queued["fingerprint"] / "adapter-started"
        with self.worker() as worker:
            deadline = time.monotonic() + 5
            while not marker.is_file() and worker.poll() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(marker.is_file())
            self.assertEqual(self.status()["status"], "running")
            self.assertEqual(learning.run_once(self.state), {"outcome": "busy"})
            worker.kill()
            worker.communicate(timeout=5)
            self.assertEqual(learning.run_once(self.state), {"outcome": "busy"})
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                result = learning.run_once(self.state)
                if result["outcome"] != "busy":
                    break
                time.sleep(0.02)
            self.assertEqual(result["outcome"], "accepted", result)
            self.assertEqual(self.status()["last_job"]["reason"], "validation_passed")
        self.assertEqual(self.queue(self.request)["outcome"], "duplicate")
        self.assertEqual(self.status()["counts"]["accepted"], 1)

    @unittest.skipUnless(learning.SANDBOX.is_file(), "macOS sandbox required")
    def test_interrupted_sealed_job_without_receipt_stays_consumed(self) -> None:
        self.queue(self.request)
        started = learning.next_job(self.state)
        self.assertIsInstance(started, tuple)
        self.assertEqual(self.status()["status"], "running")
        self.assertEqual(learning.run_once(self.state)["reason"], "interrupted_holdout_consumed")
        self.assertEqual(self.queue(self.request)["outcome"], "duplicate")
        revised = dict(self.request, candidate={"window": 4})
        self.queue(revised)
        self.assertEqual(learning.run_once(self.state)["reason"], "holdout_already_consumed")


if __name__ == "__main__":
    unittest.main()
