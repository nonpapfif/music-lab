# Test supervisor

The export pilot exercises a crossed register and an idle left hand through the normal
engrave entry point. It checks for two aligned staves with the right hand above the left.
The real score pilot measures agreement between local note estimators on aligned excerpts.

Python runs the tests and records the exit status. Luna low plans a focused test. Sol medium
proposes a source change and any additional check. A separate Sol medium invocation reviews
the source diff and evidence. It accepts the result, specifies the next correction and test,
or records a confirmed blocker. Repeated evidence stops the loop for inspection.

## Run and inspect

Create a dedicated Git checkout at `runs/test-supervisor/<run-id>/checkout` from the approved
revision. Use the [Music Copy interpreter and assets directory](music-copy.md#runtime-and-assets). Verify
the configured model and effort pairs with the installed Codex CLI before launch.

Start `python -m studio supervise` with `--output` set to the run directory, `--checkout`
set to its checkout, `--source` set to the approved Git SHA, and `--codex` set to the CLI
path. A per-user launchd job can keep the controller independent of the chat. One lock
protects each run. The controller records the approved revision, controller checksum, input
manifest identity, criteria, allowed candidate transitions, and job evidence.

Each test or model job has a declared deadline. Defaults are 600 seconds for local tests and
1,200 seconds for model calls. Use `--test-timeout` and `--model-timeout` to set budgets for
the workload when creating the run. Resuming requires the same budgets. On a timeout or
an error after launch, the worker stops its process group and waits for the child before
writing an exit receipt. An exit without a receipt or ambiguous process identity requires
reconciliation before retrying. A user logout or machine shutdown can interrupt a job.

Check launchd, worker identity, child identity, exit receipts, and review output together.
The controller can reuse completed jobs after a restart when their bound inputs, candidate,
command and evidence agree. Terminal states also check the current candidate and saved
evidence. A legacy state without these bindings stays available for inspection. Start a new
run from an approved source and input set after checking the old run's workers have stopped.

## Scope and publication

The export pilot allows edits to `musiccopy/transcription/audio_worker.py` in the dedicated checkout. The
real pilot allows edits to `musiccopy/verification/score_pilot_candidate.py`. Model roles receive source
and test evidence through standard input. The model launcher disables tool features and
applies a macOS file policy to the model CLI. It can read the checkout and use its own
schema and reply directory. It cannot read other files in the run, including inputs,
calibration and holdout evidence. Python runs regression and generated checks under a
network-denied sandbox with writes limited to the run scratch directory. Real pilot checks
cannot read the frozen input directory. Keep private run artifacts local and
publish reviewed source and applicable checks through the repository's pull request workflow.

The reviewer can replace a conflicting generated check by naming the failed file, recording
the conflict, and specifying a replacement. Earlier checks and their results remain with
the run. Adding a passing check alone does not resolve an unchanged comparison failure.

## Real score pilot

Use the mounted external volume for the real pilot directory and pass its root as
`--score-volume`. Prepare two aligned excerpts with `python -m musiccopy.verification.prepare_score_pilot` in the Music Copy interpreter.
The primary estimator is Tsumugi. TabCNN provides the guitar comparison and MuScriptor
provides the piano comparison. The optional `--guitar-alternate` pass adds MuScriptor
guitar candidates. The preparation commands record checksums before the run.

Candidate selection executes as a separate process with a macOS deny-by-default profile.
It receives the part name and primary and optional alternate notes on standard input.
The evaluator saves the returned notes before opening reference files. It evaluates
the saved notes and records their checksums.

The comparison matches notes by exact pitch, onset within 80 ms, and duration overlap.
Each part needs ten reference notes, 70 percent precision, and 60 percent recall. At least
80 percent of matched notes must have release error within 120 ms and a duration ratio of
at least one half. Onset and release errors are reported separately. Reviewed essential-role
requirements may be recorded before the run as `essential_roles` in `recording.json`. Map
window and part to a role name and its allowed alternatives. Each alternative lists zero-based
indices in the filtered reference note sequence. Every declared role needs a complete
alternative. Unannotated role coverage remains unreviewed. Listening and full score coverage
have separate review requirements.

The model loop receives calibration results only. After calibration and regression checks
pass and the reviewer accepts the candidate, Python freezes its source and runs the final
holdout once. A failed holdout ends the run with its evidence. Further development requires
a fresh holdout for another independent final assessment.
