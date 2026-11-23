# stem-analysis

## Role

Separate target stems and document the audible layers in a reference recording.

## Input

A reference recording, its timeline, and the passages or instruments to inspect.

## Output

Aligned stems, a layer map, and evidence for coverage, bleed, and unresolved layers.

## Inspect a recording timeline

From this repository, use Python 3.11 or later to read a bundle written by
[recording-timeline](https://github.com/nonpapfif/recording-timeline).

```sh
python -m stem_analysis inspect-timeline /path/to/bundle/manifest.json
```

The entry point is `stem_analysis.py`. The command verifies the v1 contract, the prepared audio and timeline hashes, the native FLAC
stream information, the source trim, and the bar and section coordinates. It prints the manifest as
JSON with an absolute `audio_path` for the prepared FLAC. `audio.path` remains relative to the
manifest directory.
`source.identity_basis` says whether `recording_id` identifies the original or the prepared audio.
The command leaves the bundle untouched. Errors are reported on standard error with a nonzero
exit status. Stem separation and layer analysis are outside this command.

Run the offline checks with `uv run --locked pytest -q`.

## Inspect a recording timeline in Docker

From this checkout, build the Linux CLI image and mount the entire recording bundle read-only.

```sh
docker build -t stem-analysis:local .
docker run --rm --network none \
  --mount type=bind,src=/path/to/runs/recording,dst=/recording,readonly \
  stem-analysis:local inspect-timeline /recording/manifest.json
```

The command prints a verified timeline manifest. Use the same image for `inspect-layer-map`
with the directory containing the map mounted read-only.

Run the existing tests offline. They cover timeline validation and bundle publication with
generated audio and an injected separation worker.

```sh
docker build --target test -t stem-analysis:test .
docker run --rm --network none stem-analysis:test
```

## Separate selected stems

Install the locked project dependencies with `uv sync --locked`. Set the asset root to the
directory containing `models/`, `vendor/msst/`, and `environments/msst/`.

```sh
uv run --locked python -m stem_analysis separate /path/to/recording/manifest.json \
  /path/to/new/stem-bundle --model msst-6 --targets vocals --assets-root /path/to/assets
```

The model registry and MSST environment lock are bundled under
[`stem_separation/config`](stem_separation/config/). The existing Mac MSST environment runs
in its own interpreter. Use `--model htdemucs` or `--model htdemucs_6s` with the `demucs` extra
and the matching cached checkpoint for the Demucs backends. Version 1 requires every selected
output to match the prepared input's exact rate, channels, and frame count. Select only
outputs supported by the checkpoint configuration. For example, the bundled `msst-6`
configuration emits vocals.

For the archived ListrA guitar experiment, prepare an already isolated guitar stem with
`recording-timeline`. Use `--model lead-rhythm-listra92 --targets lead-guitar rhythm-guitar`.
The guitar model runs on CPU and verifies both asset hashes. The rhythm estimate is the input
guitar minus the predicted lead. The manifest records the distinction for downstream users.

`stem_analysis.py` dispatches to `stem_separation/bundle.py`. A successful run publishes the
manifest path on standard output and creates a new directory with these files.

| File | Contents |
| --- | --- |
| `manifest.json` | Recording ID, timeline revision, input hash, model identity, and relative paths and hashes for the stems and layer map |
| `stems/*.flac` | Aligned audio with the applied playback gain recorded in the manifest |
| `instrument-map.json` | Layer candidates, per-bar level in prepared-audio seconds, bass ambiguity where applicable, and the mix-minus-selected-stems level |
| `local-worker/` | Local raw output and worker evidence |

The layer map measures the worker's WAV before the bundle applies FLAC playback gain. The
analysis signal is mono at 22.05 kHz.
The residual also contains the parts that were left out of a partial extraction. Audibility and
instrument attribution remain unresolved until corroborated.

Read the completed bundle in [audio-transcription](https://github.com/nonpapfif/audio-transcription).

```sh
python -m audio_transcription inspect-stems /path/to/stem-bundle/manifest.json \
  --recording /path/to/recording/manifest.json
```

The local worker, model registry, plan runner, exports, and MVSep batch workflow were migrated
from [rearrange](https://github.com/nonpapfif/rearrange/tree/693dbce80b3fcbf0f94db1ff35622c703ea908da).
The `separate` command uses local inference. Existing Music Copy plans and MVSep resume state
continue through the existing plan and batch entry points.

## Separate with Demucs on Linux CPU

Build the optional `demucs` target from this checkout. Mount the existing `TORCH_HOME` directory
whose `hub/checkpoints/` contains the selected model. The checkpoint is
`955717e8-8726e21a.th` for `htdemucs` and `5c90dfd2-34c22ccb.th` for `htdemucs_6s`.

```sh
docker build --target demucs -t stem-analysis:demucs .
docker run --rm --network none \
  --mount type=bind,src=/path/to/runs/recording,dst=/recording,readonly \
  --mount type=bind,src=/path/to/runs,dst=/output \
  --mount type=bind,src=/path/to/torch,dst=/models/torch,readonly \
  stem-analysis:demucs separate /recording/manifest.json /output/stems \
  --model htdemucs --targets vocals
```

The command writes `/path/to/runs/stems/manifest.json` and the aligned stem bundle. Verify
both bundles with `audio_transcription inspect-stems`. The Linux arm64 smoke test used
`htdemucs` for vocals and `htdemucs_6s` for piano. The MSST model worker uses the native
macOS interpreter and runtime, including Metal via MPS for the backends configured to use it.

## Run a saved separation plan

Use the plan runner with an existing instrument-map plan and the local assets it specifies.
The MSST models use the macOS assets and runtime described above. The background command
uses the same plan and local worker as a foreground run.

```sh
export STEM_ANALYSIS_ASSETS_ROOT=/path/to/assets
uv run --locked python -m stem_separation.separation_orchestrator check --plan /path/to/plan.json
uv run --locked python -m stem_separation.separation_orchestrator launch --plan /path/to/plan.json
uv run --locked python -m stem_separation.separation_orchestrator status --plan /path/to/plan.json
```

The entry point is `stem_separation/separation_orchestrator.py`. Look under the plan's
`work_dir` for `preflight.json`, `workflow.json`, `orchestrator.log`, and the output
paths recorded in the state. The launcher prints the worker PID. To stop a detached local run,
verify the PID belongs to the launched worker and send TERM to its process group. Wait for the
worker to exit before launching the same plan again. Restart uses saved outputs whose hashes
still match. Verify progress with `status`.

## Run an existing MVSep batch

Use the existing API-specific plan and work directory. Preparing a fresh directory creates a
state file. Use the same directory when resuming.

```sh
uv run --locked python -m stem_separation.mvsep_batch prepare --work-dir /path/to/batch \
  --plan /path/to/api-plan.json
uv run --locked python -m stem_separation.mvsep_batch launch --work-dir /path/to/batch
uv run --locked python -m stem_separation.mvsep_batch status --work-dir /path/to/batch
```

The entry point is `stem_separation/mvsep_batch.py`. The batch directory contains
`state.json`, `worker.log`, `worker.pid`, and the output files recorded in its state.
To stop locally, verify the process recorded in `worker.pid` and send TERM to that worker.
Already submitted provider jobs can continue. Restart with the same directory so the worker
can use saved provider job IDs. New submissions require an explicit allowance via
`--max-paid-jobs`. Check the downloaded results with `status`.

## Run the maintenance tools

Run the following one-off tasks via `uv run --locked python -m stem_separation.<module>`.
Set `STEM_ANALYSIS_ASSETS_ROOT` before using the local model or maintenance commands.

| Module | Arguments | Result and success check |
| --- | --- | --- |
| `setup_separation_environments` | `msst` | Read the install result and lock under `runs/mvsep-model-setup/` in the asset directory. |
| `download_separation_models` | `--models msst-6` | Check the downloaded assets and their hashes in `runs/mvsep-model-setup/assets.json`. |
| `separation_model_worker` | `--job /path/to/job.json --validate` in the MSST interpreter | Confirm `model_loaded` in `validation.json` in the job output directory. Remove `--validate` to render the job's requested stems. |
| `local_separate` | `--model guitar-bsroformer --input /path/to/audio.flac --output /path/to/output --targets guitar` in the MSST interpreter | Verify the completed output manifest and saved stem hashes. |
| `cleanup_verified_wavs` | `--plan /path/to/plan.json` | Read the sample-verification and deletion report under `runs/audio-storage-cleanup/`. |

## Review legacy layer evidence

Runtime locks and selected original research scripts are documented in
[legacy separation research](research/legacy-separation/). Historical model inventories and smoke
reports remain in the local research archives.
Use `python -m stem_analysis inspect-layer-map /path/to/instrument-map.json` to inventory a
historical manual map while keeping its labels and review state. The command in
`stem_analysis.py` emits JSON on standard output. Original imported stems and manual maps
are referenced from the local data inventory. Run `uv run --locked pytest -q` for local checks.


## Local learning and monitoring

Use mixtures with independently known stems to compare separation and leakage. Keep commercial-recording model hypotheses separate from reviewed layer evidence.
This on-demand CLI has no persistent job counter. The [music dashboard](http://127.0.0.1:3000/d/music-projects) shows the observation scope.
See the [local evaluation plan](</Users/elsholtzia/Projects/Project Index/Projects/music-local-learning.md>) for the acceptance criteria.
