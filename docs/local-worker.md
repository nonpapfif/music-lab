# Local unattended research

The user requested continuous local execution on October 31, 2026. Python/PyTorch perform
the work without LLM calls, external AI APIs, or scheduled Codex turns. Read status when
the user asks; do not send periodic conversational updates.

## Current experiment

Compare noise-negative training and an absolute-level channel in four conditions. For each
seed, all models share initialization, eight foreground examples, and two background
examples per step. Toggle background loss and the level channel independently. Preserve
single notes, strums, clean, drive, delay, octave, and drive+delay.

Each model trains for 2,000 steps. The first block pairs three seeds across four arms.
Subsequent blocks use new shared seeds to replicate the same conditions, not to search
architectures or accumulate training in one model. Configuration:
`config/factorial-research.json`. [Experiment details](noise-level-experiment.md).

The worker does not autonomously write source or implement new architectures. Chorus,
reverb, and continuous bend/slide recovery are not implemented in this training prototype.
Outputs are research candidates, not approved scores or verified song accuracy.

## Splits and evaluation

- P1 single-note assets: 138 training samples.
- P2: 137 validation samples; exclude the unmatched source-MIDI asset.
- P3 music01: full DI/amp recording, about 72.5 seconds, for external development.
- P3 music02: reserved and unused by this loop.

Keep transforms of the same DI in one split. Freeze 100 gain-varied guitar cases and 32
silence/noise cases. Record false notes, quiet-note misses, arrangement, and origins
separately. Aggregate only seeds with all four arms complete. Do not promote models from
synthetic scores alone. Source MIDI and extracted assets remain human-unreviewed.

The legacy experiment and NNLS evidence are preserved under
`runs/archive/continuous-v1-20261031-184218/`.

## Prepare and start

```bash
.venv/bin/python -m scripts.prepare_research_data
.venv/bin/python -m scripts.research_service start
```

Preparation fetches selected public sources and records provenance/hashes. Repeated
training reads local files; it does not repeatedly download data.

The user LaunchAgent is installed at
`~/Library/LaunchAgents/com.elsholtzia.guitar-transcription.research.plist`.
It runs independently of Codex/Terminal, starts after login, and restarts after abnormal
exit from a checkpoint. Restart attempts are throttled to at least 60 seconds between
launches. Inspect errors if failures repeat.

Power and login must remain available. `caffeinate -i` prevents idle system sleep while
preserving display sleep. Existing global sleep settings and other agents are unchanged.

## Status and stop

```bash
.venv/bin/python -m scripts.research_service status
.venv/bin/python -m scripts.research_service stop
.venv/bin/python -m scripts.research_service start
```

Status reads saved state without rerunning training. Stop writes a persistent marker,
requests checkpointing, waits up to 15 seconds, and unloads this agent. Start clears the
marker. The marker prevents an intentionally stopped run from restarting at login.

| Path | Contents |
| --- | --- |
| `runs/continuous/status.json` | Current state, refreshed about every five seconds and at validation. |
| `runs/continuous/progress.json` | Completed trial boundary and next index. |
| `runs/continuous/comparison.json` | Paired comparisons for completed seeds. |
| `runs/continuous/manifest.json` | Configuration, splits, and alignment candidates. |
| `runs/continuous/worker.log` | Rotating execution/error log. |
| `runs/continuous/trials/` | Completed trial reports. |
| `models/continuous/latest.pt` | Resume state, saved about every 60 seconds and at stop/end. |
| `models/continuous/primary-*.pt` | First 12 models and results. |
| `models/continuous/latest-*.pt` | Most recent completed model per arm. |

A hard crash may repeat work since the last checkpoint, normally about 60 seconds or
longer if a step/validation is slow. Graceful stops save current progress. Bitwise GPU
reproduction is not guaranteed.

Keep logs and weights bounded; do not accumulate generated audio. CPU work uses four
threads. Fail explicitly below 5 GiB free disk. GPU load depends on the current work.
A source/data/configuration mismatch raises an error rather than mixing checkpoints.
Stop, preserve the old run, and start a new version when changing those inputs.
Audio, models, and run artifacts remain excluded from Git.

## Separate simulation worker

A separate local service tests completed models. It has its own label, logs, and lock.
Use `.venv/bin/python -m scripts.simulation_service status`.
[Coverage and failures](pre-review-simulation.md) describe its 674 cases.
