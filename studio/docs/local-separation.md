# Local-first stem separation

Keep audio, models, environments, and runs under the configured asset and run directories.
Keep API keys under `~/.config/secrets`. See [Music Copy runtime setup](music-copy.md#runtime-and-assets).

## Runtime and models

The Music Copy environment runs plan checks, orchestration, MVSep API jobs, and file validation.
The separate `environments/msst/bin/python` runs the local models. The original macOS setup
uses uv Python 3.12.15, Torch 2.11.0, and Torchaudio 2.11.0 in both environments. Restore these
versions when reusing the original setup. Each environment has its own site-packages.
These environments and model assets live in the main checkout's `~/Projects/music/music-lab/studio/`.
From another worktree or checkout, run `export MCOPY_ASSETS_ROOT="$HOME/Projects/music/music-lab/studio"`
to use them.

The [packaged assets](../stem_separation/config/) include the registry, MSST requirements,
and vendor patch. The plan runner and Music Copy use a custom
`studio/config/separation-models.json` when present and otherwise use the packaged registry.
Plans may explicitly name another registry, including an existing absolute path.
Timeline extraction uses the packaged registry.

Separation children ignore `PYTHON*` environment settings, so install their packages in
the selected interpreter's own environment.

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
| `python -m stem_separation.separation_model_worker` | Extract selected outputs through a local model |
| `python -m stem_separation.mvsep_batch` | Prepare, submit, poll, and download explicit API jobs |

MVSep uses the `MVSEP_API_TOKEN` environment variable first and may read the specified key file.
Use the environment variable's name as the credential filename. New submissions require an
explicit job allowance. See [MVSep workflow](mvsep-workflow.md).

`config/separation-local-first.json` is an empty, recording-independent default plan.
Its paths are relative to `studio/`. It has no tracks or extraction jobs, so it cannot
start an extraction. Use `--plan` with a recording-specific plan to run or resume a workflow.
Supply a matching API fallback plan when defining eligible fallback candidates. Relative input
paths in an MVSep API plan are resolved from the plan file's directory.

To resume an existing workflow, pass its unchanged saved plan to `--plan` if all paths
still resolve. For an old bundled plan with relative paths, make a copy and write absolute
paths for the old inputs and work directories. Set its `registry` to the absolute path of
`studio/stem_separation/config/separation-models.json` in this checkout. An old absolute
registry path that no longer exists can fail with `FileNotFoundError`. Use the old API plan
paths so their relative inputs still resolve in place. Use `status` and `check` with the
copied plan; `check` writes `preflight.json` in its work directory. Keep the original plan
and saved workflow state in place.

The runner compares the entire resolved plan hash with `workflow.json`. An edited plan
cannot resume a saved workflow with a different hash: `run` reports
`Execution plan has changed; use a separate work directory`, and `launch` reports the
failure in its worker log. To run an edited plan again, use a new work directory and
new output paths rather than overwriting the saved run.

For a different recording, use absolute paths and bind a new plan and work directory to its
source ID, input SHA-256, instrument-map revision, and selected target IDs. Group local jobs by
recording and model.
Use the same confirmed inputs and target list for any fallback candidates.

```sh
uv run --locked python -m studio separation check --plan /path/to/separation.json
uv run --locked python -m studio separation status --plan /path/to/separation.json
uv run --locked python -m studio separation launch --plan /path/to/separation.json
```

The same actions are available directly through
`python -m stem_separation.separation_orchestrator`. Use `run` to stay in the foreground
or `validate` to check that the selected models load. Both use the plan's separate MSST worker.
The check writes `preflight.json` under the plan's `work_dir`. Use `launch` to start
a background run and print its PID. The work directory contains `workflow.json`,
`orchestrator.log`, and the paths recorded in the state. To stop a detached local run, verify the worker PID from the
launcher or status file, then send TERM to that worker's process group. Wait for it to
exit before launching the same plan again. Restart checks the hashes of the saved outputs.
Use the `worker_alive` field in `status` to check the lock alongside the saved status.
The runner rejects multiple targets that claim the same local stem path, including aliases
with the same delivery name. An independently launched MVSep worker has its own
`worker.pid` in the API work directory.

## Maintenance

From `studio/`, run the first two modules with Studio or Music Copy Python. Run the two
model commands with the separate MSST Python.

| Command | Result and success check |
| --- | --- |
| `python -m stem_separation.setup_separation_environments msst` | Read the install result and lock under `runs/mvsep-model-setup/` in the assets directory. |
| `python -m stem_separation.download_separation_models --models msst-6` | Check downloaded asset hashes in `runs/mvsep-model-setup/assets.json`. |
| `python -m stem_separation.separation_model_worker --job /path/to/job.json --validate` | Confirm `model_loaded` in the job output directory's `validation.json`. Omit `--validate` to render its requested stems. |
| `python -m stem_separation.local_separate --model guitar-bsroformer --input /path/to/audio.flac --output /path/to/output --targets guitar` | Check the Music Copy single-job manifest and stem hashes. |

Maintenance receipts and logs go under `runs/mvsep-model-setup/` in the
[assets root](music-copy.md#runtime-and-assets).

## Review and storage

Use verified existing inputs and outputs first. Only unsupported local targets, execution
failures, and technical validation failures qualify for automatic fallback selection. Document
a sound quality concern with listening or user feedback. The `not_reviewed` state alone
does not qualify for a new API job.

Check duration, channels, sample rate, finite samples, silence, and decoding. The
`stem_separation.audio_storage.verify_flac` function checks the WAV-to-FLAC sample conversion.
Exclude silent
outputs from delivery. Keep FLAC and 320 kbps MP3. Remove WAV after verifying all FLAC samples.
Delivery ZIPs contain MP3. Residual tracks are excluded by default and can be compared with
the mix and extracted stems when needed.

Record technical checks and listening review separately. Keep `not_reviewed` when no listening
check took place. Model families can have different weights and settings across providers.
Instrument confirmation and source attribution require separate evidence.
