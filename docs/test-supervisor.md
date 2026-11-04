# Test supervisor

The first milestone verifies keyboard staff export and the existing guitar and pipeline
checks. The fixtures exercise a crossed register and an idle left hand through the normal
engrave entry point. The output must contain two aligned staves with right hand above left
hand. The initial scope covers synthetic score export.

Python runs the tests and records their exit status. Luna low plans a focused test. Sol
medium proposes a source change and any additional check. Astra medium reviews the test
results and the source diff, then accepts the result, specifies the next correction and
test, or records a confirmed blocker. Each revision reruns the acceptance fixture, existing
tests, and accumulated checks. Repeated evidence ends the run for inspection.

## Run and inspect

Create a dedicated Git checkout at `runs/test-supervisor/<run-id>/checkout` from the approved
revision. Use the existing `.venv` and `environments/muscriptor` Python interpreters. Verify
the three configured model and effort pairs with the installed Codex CLI before launch.
Use the signed-in ChatGPT Codex account for the development roles.

Start `scripts/test_supervisor.py` with `--output` set to the run directory, `--checkout` set to
its checkout, `--source` set to the approved Git SHA, and `--codex` set to the installed CLI
path. A per-user launchd job keeps the controller independent of the chat. An active run
holds one lock. The run directory contains `state.json`, per-job `worker.json`, `target.json`,
and `exit.json`, and per-cycle evidence and candidate hashes.

Check launchd, the recorded child identity, and the actual exit and review evidence together.
The controller can reuse a completed job record after a restart. An ambiguous child identity
stops the run for reconciliation. A user logout or machine shutdown can interrupt a job.

## Scope and publication

The initial pilot allows edits to `scripts/audio_worker.py` in the dedicated checkout. The
model roles receive source and test evidence with tool execution disabled. Python runs
test code under a network-denied sandbox with writes limited to the run scratch directory.
Additional checks live with the run evidence. Publish the reviewed source and applicable
checks through the repository branch and pull request workflow. Keep the private run
artifacts local.

## Real score pilot

Use the mounted external volume for the real pilot directory, dedicated checkout, job logs,
input excerpts, note candidates, and reports. Pass the mount root as `--score-volume`.
The launcher requires that mount. Keep the source recording and model installations in place.

Prepare two aligned excerpts with `scripts/prepare_score_pilot.py`. Save primary estimates
with Tsumugi, use TabCNN as the guitar comparison, and use MuScriptor as the piano comparison.
Prepare the alternate guitar candidate with `--guitar-alternate` and the existing MuScriptor
weights. Record source and input hashes before the comparison loop. Use separate calibration
and holdout windows and keep individual holdout discrepancies out of model prompts.

The pilot matches each note once by exact pitch, onset within 80 ms, and overlapping duration.
Require at least ten reference notes, 70 percent precision, and 60 percent recall for each part
in each window. These are pilot criteria for agreement between estimators on aligned stems.
Listening evidence and full score coverage have their own review requirements.

Astra reviews the original comparison and each revised result. Sol may change the candidate
selection module in the isolated checkout. The evaluator, audio excerpts, references, and
thresholds stay fixed throughout the run. A pass requires both parts and the regression suite.
Preserve failed comparisons and any evidence that shows the current candidate pool cannot
support the required coverage.

Astra can replace a conflicting generated check by naming the failed file, recording the conflict,
and specifying a replacement test. Preserve the retired file and its earlier results. A new
passing generated check alone does not count as progress on an unchanged comparison failure.
