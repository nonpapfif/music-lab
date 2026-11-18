# Run the finite tone supervisor

Run these commands from the project root after generating the readable library. Use new output
paths and replace `RUN_ID` with a unique identifier.

```sh
.venv/bin/python -m minifreak_lab.experiments plan --out outputs/tone-plan-RUN_ID
.venv/bin/python tools/tone_supervisor.py prepare \
  --run outputs/tone-run-RUN_ID \
  --plan outputs/tone-plan-RUN_ID/plan.json \
  --milestone documentation/tone-milestone.md
plutil -lint outputs/tone-run-RUN_ID/service.plist
launchctl bootstrap "gui/$(id -u)" "$PWD/outputs/tone-run-RUN_ID/service.plist"
.venv/bin/python tools/tone_supervisor.py status --run outputs/tone-run-RUN_ID
```

The service uses frozen source and plan copies, and pins the original inputs, plugin,
Python environment, and installed Codex CLI. The order is preflight, validation, 192 case
renders, calibration, four final prompts, and independent Astra review. Codex review uses the
existing local authorization and read-only sandbox.

Preflight, unittest, Ruff, and mypy each get twice the planned per-case timeout. Aggregation
gets one case timeout. A render wrapper gets an additional 15 seconds to record its outcome.
Independent review has a 20-minute limit.

## Inspect and pause

The status command reports launchd, controller phase, worker and child identity, and the exit
receipt. The run keeps per-job logs, case results, calibration, final tone artifacts, and
review evidence. Read `state.json` with the job evidence before diagnosing a stopped run.

```sh
touch outputs/tone-run-RUN_ID/pause
```

The current job can finish and leave a receipt. The controller pauses before the next job.
After resumption is authorized, remove the pause file and start the registered service again.

```sh
rm outputs/tone-run-RUN_ID/pause
launchctl kickstart "gui/$(id -u)/com.elsholtzia.minifreaklab.tone-supervisor-tone-run-RUN_ID"
.venv/bin/python tools/tone_supervisor.py status --run outputs/tone-run-RUN_ID
```

The controller reuses a matching receipt or waits for the matching live worker. Ambiguous
process identity or evidence stops at `investigate`. A scoped fix preserves the old run and
uses a new frozen run. The `complete` phase requires passing mechanical evidence and an
independent review bound to its hashes.

The service runs independently of the chat while the macOS user session remains active.
This setup registers a job in the current login session.
