# Local unattended research

The user requested continuous local execution on October 31, 2026. Python/PyTorch perform
the work without LLM calls, external AI APIs, or scheduled Codex turns. Read progress when
the user asks. Do not send periodic conversational updates.

## Current experiment

The active version is `performance-temporal-v2`, configured in `config/note-research.json`.
Two networks share parameter shapes, initial weights, batches and augmentation draws.
Only the temporal dilations differ. Three paired seeds form the first six-model block.
Each model trains for 3,000 steps. Later blocks repeat the same experiment with new paired
seeds. They do not accumulate training in one model or autonomously change source code.

[Data, decoder changes, evaluation and limitations](note-recovery.md).

The earlier factorial research and simulation services are stopped. Their outputs remain
under `runs/continuous`, `models/continuous` and `runs/pre-review-v1`. The transition report
at `runs/note-v2/legacy-transition.json` records saved status and artifact hashes. The
previous prototype archive also remains at `runs/archive/continuous-v1-20261031-184218/`.

## Prepare and control

```bash
.venv/bin/python -m scripts.prepare_note_data
.venv/bin/python -m scripts.note_service start
.venv/bin/python -m scripts.note_service status
.venv/bin/python -m scripts.note_service stop
```

Preparation downloads selected public ZIP members once. Later calls verify their saved
SHA-256 hashes. The training worker reads local files and makes no network requests after
preparation. Start requires the prepared manifest and rejects loaded legacy research or
simulation agents to avoid GPU contention.

The user LaunchAgent is installed at
`~/Library/LaunchAgents/com.elsholtzia.guitar-transcription.note-v2.plist`.
It runs independently of Codex/Terminal. It starts after login and resumes its last saved
checkpoint after an abnormal exit. Restart attempts are throttled by 60 seconds. Stop
writes a persistent marker and waits up to 20 seconds before unloading the agent.
Start clears that marker. A saved marker prevents training after an intentional stop.

Power and login must remain available. `caffeinate -i` prevents idle system sleep while
allowing display sleep. Existing global settings and unrelated agents remain unchanged.

## Outputs

| Path | Contents |
| --- | --- |
| `runs/note-v2/status.json` | State, model/seed, training step and last quick development scores. |
| `runs/note-v2/progress.json` | Completed trial boundary and next index. |
| `runs/note-v2/comparison.json` | Completed seed pairs and primary mean F1 by condition. |
| `runs/note-v2/manifest.json` | Source revision, fingerprint, configuration, splits and scope. |
| `runs/note-v2/latest-development.json` | Most recent 500-step quick development report. |
| `runs/note-v2/trials/` | Full development report at each 3,000-step trial boundary. |
| `runs/note-v2/worker.log` | Rotating execution/error log. |
| `runs/note-v2/probes.json` | Oracle-decoder and controlled resynthesis diagnostics. |
| `models/note-v2/latest.pt` | Optimizer, model and resume state, normally saved every 60 seconds. |
| `models/note-v2/primary-*.pt` | First six completed models. |
| `models/note-v2/latest-*.pt` | Most recent completed model per arm. |

Graceful stops checkpoint the current step. A hard crash can repeat work since the last
checkpoint, normally about 60 seconds or longer during slow evaluation. Exact GPU replay
is not guaranteed. Fingerprints reject changed source/data/configuration rather than
mixing experiments. Preserve a run before changing those inputs.

Logs rotate and retained weights are bounded. CPU work uses four threads. The worker fails
below 12 GiB free disk. Dataset, audio, model weights and run artifacts stay excluded from Git.
No automatic promotion follows development metrics or reconstruction distance.

To return to the earlier experiment, stop v2 before using `scripts.research_service start`.
Restart `scripts.simulation_service` separately only if that older evaluation is needed.
