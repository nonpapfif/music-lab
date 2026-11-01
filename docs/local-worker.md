# Local unattended research

Project paused by the user on November 1, 2026. All four project LaunchAgents are unloaded.
Their installed definitions are retired with the local checkout after backup verification.
The commands below describe the historical setup; do not run `start` until the user resumes.
See [the final state](pause-status.md) and [restoration instructions](restart.md).

The user requested continuous local execution on October 31, 2026. Python/PyTorch perform
the work without LLM calls, external AI APIs, or scheduled Codex turns. Read progress when
the user asks. Do not send periodic conversational updates.

## Current experiment

The last active version was `matched-negative-band-v3`, configured in
`config/note-noise-research.json`. Both arms use the long-context network and identical
foregrounds. Only band-pass negative filter ranges differ. Three paired seeds form the
first six-model block. Each model trains for 3,000 steps. Later blocks repeat the same
experiment with new seeds. They do not autonomously change source or architecture.

[Failure attribution, experimental controls and limitations](note-error-attribution.md).

The factorial research, simulation and temporal v2 services are stopped. Their outputs
remain under their original run/model directories. Temporal v2 stopped at trial 37,
step 806, with 111,806 total steps. Its status, model hashes and exact source archive are
recorded under `runs/note-diagnostic-v1/`. Preserve those artifacts. Changed source must
not resume the older fingerprint. The earlier prototype archive also remains at
`runs/archive/continuous-v1-20261031-184218/`.

## Prepare and control

```bash
.venv/bin/python -m scripts.prepare_note_data
.venv/bin/python -m scripts.note_negative_service start
.venv/bin/python -m scripts.note_negative_service status
.venv/bin/python -m scripts.note_negative_service stop
```

Preparation downloads selected public ZIP members once. Later calls verify their saved
SHA-256 hashes. The training worker reads local files and makes no network requests after
preparation. Start requires the prepared manifest and rejects loaded legacy research or
simulation agents to avoid GPU contention.

The user LaunchAgent is installed at
`~/Library/LaunchAgents/com.elsholtzia.guitar-transcription.note-noise-v3.plist`.
It runs independently of Codex/Terminal. It starts after login and resumes its last saved
checkpoint after an abnormal exit. Restart attempts are throttled by 60 seconds. Stop
writes a persistent marker and waits up to 20 seconds before unloading the agent.
Start clears that marker. A saved marker prevents training after an intentional stop.

Power and login must remain available. `caffeinate -i` prevents idle system sleep while
allowing display sleep. Existing global settings and unrelated agents remain unchanged.

## Outputs

| Path | Contents |
| --- | --- |
| `runs/note-noise-v3/status.json` | State, model/seed, training step and last quick development scores. |
| `runs/note-noise-v3/progress.json` | Completed trial boundary and next index. |
| `runs/note-noise-v3/comparison.json` | Completed seed pairs and primary mean F1 by condition. |
| `runs/note-noise-v3/manifest.json` | Source revision, fingerprint, configuration, splits and scope. |
| `runs/note-noise-v3/latest-development.json` | Most recent 500-step quick development report. |
| `runs/note-noise-v3/trials/` | Full development report at each 3,000-step trial boundary. |
| `runs/note-noise-v3/worker.log` | Rotating execution/error log. |
| `models/note-noise-v3/latest.pt` | Optimizer, model and resume state, normally saved every 60 seconds. |
| `models/note-noise-v3/primary-*.pt` | First six completed models. |
| `models/note-noise-v3/latest-*.pt` | Most recent completed model per arm. |

Graceful stops checkpoint the current step. A hard crash can repeat work since the last
checkpoint, normally about 60 seconds or longer during slow evaluation. Exact GPU replay
is not guaranteed. Fingerprints reject changed source/data/configuration rather than
mixing experiments. Preserve a run before changing those inputs.

Logs rotate and retained weights are bounded. CPU work uses four threads. The worker fails
below 12 GiB free disk. Dataset, audio, model weights and run artifacts stay excluded from Git.
No automatic promotion follows development metrics or reconstruction distance.

The original decoder remains the primary metric. Candidate decoder results are saved under
`candidate_decoder` in each evaluation report. Noise and recall summaries accompany the
primary paired F1 report. A gain in precision must not be reported without recall.

Stop v3 before restoring any earlier experiment. Restore its matching source revision as
well; checkpoints and source fingerprints cannot be mixed. Persistent STOP markers are
checked before source/data loading so intentionally stopped versions stay stopped at login.
