# Local-first stem separation

Keep audio, models, environments, and runs under the configured asset and run directories.
Keep API keys under `~/.config/secrets`. See [Music Copy runtime setup](music-copy.md#runtime-and-assets).

## Runtime and models

The Music Copy environment runs plan checks, orchestration, MVSep API jobs, and file validation.
The separate `environments/msst/bin/python` runs the local models. The original macOS setup
uses uv Python 3.12.15, Torch 2.11.0, and Torchaudio 2.11.0 in both environments. Restore these
versions when reusing the original setup. Each environment has its own site-packages.

The bundled model registry, MSST requirements and vendor patch come from
[stem-analysis](../../projects/stem-analysis/README.md). Existing plans may still use
`config/separation-models.json` to select the default registry. A custom registry remains usable
at the path set in the plan.

| Model ID | Use |
| --- | --- |
| `bs-roformer-sw-fixed-installed` | Primary extraction for selected vocal, drum, bass, guitar, or piano parts |
| `msst-6` | Public viperx vocal model for a specifically requested comparison |
| `mvsep-mega-53` | Selected additional instruments confirmed in the instrument map |

The SW and Mega 53 runners retain only selected outputs, with drums treated as one part by
default. After changing an environment, check dependencies and test each affected model on a
short local clip. A sample verifies execution and file properties. Full-song separation
quality needs listening review.

## Entrypoints and plans

| Command or module | Responsibility |
| --- | --- |
| `python -m studio separation` | Check previous outputs, run local jobs, and route eligible gaps |
| `musiccopy.separation.separation_model_worker` | Extract selected outputs through a local model |
| `musiccopy.separation.mvsep_batch` | Prepare, submit, poll, and download explicit API jobs |
| `musiccopy.separation.audio_storage` | Verify all samples when converting WAV to FLAC |
| `./run-mvsep.command` | Launch a separation plan in the background |

MVSep uses the `MVSEP_API_TOKEN` environment variable first and may read the specified key file.
Use the environment variable's name as the credential filename. New submissions require an
explicit job allowance. See [MVSep workflow](mvsep-workflow.md).

`config/separation-local-first.json` is the bundled Universe and KICK BACK plan. Its paths are
relative to `studio/`. It uses prepared references, instrument maps and delivery files
under `runs/mvsep-universe-kick-back-2026-10-20/`. The twelve previously delivered stems can be
reused when their saved hashes match. `config/mvsep-api-fallback.json` records the possible
fallback jobs and uses input paths relative to the file's directory.

To reuse an existing workflow with absolute plan paths, pass its saved plan to `--plan`.
For an old bundled plan with relative paths, make a copy and write absolute paths for the old
inputs, registry and work directories in that copy. Use its old API plan paths so that their
relative inputs still resolve in place. Keep the saved plan and run files at their existing paths.

For a different recording, use absolute paths and bind a new plan and work directory to its
source ID, input SHA-256, instrument-map revision, and selected target IDs. Group local jobs by
recording and model.
Use the same confirmed inputs and target list for any fallback candidates.

```sh
uv run --locked python -m studio separation check --plan /path/to/separation.json
uv run --locked python -m studio separation status --plan /path/to/separation.json
uv run --locked python -m studio separation launch --plan /path/to/separation.json
```

Use `launch` to start a background run. The plan's `work_dir` contains `workflow.json`
and `orchestrator.log`. To stop a detached local run, verify the worker PID from the
launcher or status file, then send TERM to that worker's process group. Wait for it to
exit before launching the same plan again. Restart checks the hashes of the saved outputs.
Use `status` to verify progress. An independently launched MVSep worker has its own
`worker.pid` in the API work directory.

## Review and storage

Use verified existing inputs and outputs first. Only unsupported local targets, execution
failures, and technical validation failures qualify for automatic fallback selection. Document
a sound quality concern with listening or user feedback. The `not_reviewed` state alone
does not qualify for a new API job.

Check duration, channels, sample rate, finite samples, silence, and decoding. Exclude silent
outputs from delivery. Keep FLAC and 320 kbps MP3. Remove WAV after verifying all FLAC samples.
Delivery ZIPs contain MP3. Residual tracks are excluded by default and can be compared with
the mix and extracted stems when needed.

Record technical checks and listening review separately. Keep `not_reviewed` when no listening
check took place. Model families can have different weights and settings across providers.
Instrument confirmation and source attribution require separate evidence.
