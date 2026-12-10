# Stem bundles and layer evidence

## Role

Separate target stems and document the audible layers in a reference recording.

## Input

A reference recording, its timeline, and the passages or instruments to inspect.

## Output

Aligned stems, a layer map, and evidence for coverage, bleed, and unresolved layers.

## Inspect a recording timeline

From `studio/`, use Python 3.11 or later to read a bundle written by
[Recording Timeline](recording-timeline.md). Inspection uses the standard library.

```sh
python -S -m stem_analysis inspect-timeline /path/to/bundle/manifest.json
```

The entry point is `stem_analysis.py`. It verifies the v1 contract, the prepared audio and
timeline hashes, the native FLAC stream information, the source trim, and the bar and section
coordinates. It prints JSON with an absolute `audio_path` for the prepared FLAC.
`audio.path` remains relative to the manifest directory.
`source.identity_basis` says whether `recording_id` identifies the original or the prepared audio.
The command leaves the bundle untouched. Errors are reported on standard error with a nonzero
exit status. Stem separation and layer analysis are outside this command.

## Separate selected stems

Install the locked project dependencies with `uv sync --locked`. On this Mac, the
[assets root](music-copy.md#runtime-and-assets) is the main checkout's
`~/Projects/music/music-lab/studio/`, containing `models/`, `vendor/msst/`, and `environments/msst/`.
From another worktree or checkout, run `export MCOPY_ASSETS_ROOT="$HOME/Projects/music/music-lab/studio"`
or pass that directory with `--assets-root`.

```sh
uv run --locked python -m stem_analysis separate /path/to/recording/manifest.json \
  /path/to/new/stem-bundle --model msst-6 --targets vocals
```

The model registry and MSST environment lock are bundled under
[`stem_separation/config`](../stem_separation/config/). Timeline extraction uses the packaged
registry. The existing Mac MSST environment runs
in its own interpreter. For Demucs, follow the
[cached checkpoint setup](#separate-with-cached-demucs-checkpoints). Version 1 requires every
selected output to match the prepared input's exact rate, channels, and frame count. Select only
outputs supported by the checkpoint configuration. For example, the bundled `msst-6`
configuration emits vocals.

For the archived ListrA guitar experiment, prepare an already isolated guitar stem with
`recording-timeline`. Use `--model lead-rhythm-listra92 --targets lead-guitar rhythm-guitar`.
The guitar model runs on CPU and verifies both asset hashes. The rhythm estimate is the input
guitar minus the predicted lead. The manifest records the distinction for downstream users.

### Experimental live-video keyboard ensemble (opt-in)

Use the explicit local profile when group keyboard separation is needed from a live video:

```sh
uv run --locked python -m stem_analysis separate /path/to/recording/manifest.json \
  /path/to/new/live-stems --model live-video-ensemble --targets guitar keys vocals bass
```

The `keys` stem is an equal sample-aligned average of the usual SW Fixed piano
output (with its usual delivery headroom) and Mega 53's grouped keys output.
Guitar, vocals, bass and drums use SW Fixed without blending. The separate
`piano` and `synth` targets use the existing Mega 53 outputs; no improvement
in standalone synth accuracy is claimed. Select grouped `keys` **or** individual
`piano`/`synth`, not both. The profile does not define an `other` stem.

The manifest records each component model hash and target route. Both networks
run sequentially in the existing MSST interpreter, with the same input clock.
This option does not alter any existing model, the default Music Copy model,
or the default separation plan. The controlled live-like benchmark and
limitations are in [the research utilities](../research/README.md); real video
stems still require listening and instrument-role review.

In the 2026-12-03 controlled live-condition experiment, grouped keys improved
against SW piano on all three synth-active Slakh excerpts (mean paired
+0.53 dB SDR and +2.21 dB SI-SDR) and two of three independent provider-labelled
SonicSets piano excerpts (+1.18 dB SDR and +9.34 dB SI-SDR mean paired).
The latter mean SI-SDR gain is influenced by one failed SW estimate; the
median paired gain is +1.20 dB. Direct Mega can beat the blend, and standalone
synth accuracy remains unresolved. Guitar output is unchanged by this profile.
Three further piano-only Slakh holdout excerpts did not improve in standard
SDR; active-reference SDR was essentially unchanged on average, as was
SI-SDR. Use the existing piano model for known piano-only recordings unless
an alternate estimate is justified by comparison. The grouped option is
intended for keyboard mixtures, not a universal replacement for piano.

The larger follow-up used 24 frozen, full-source Slakh test tracks with active
guitar and keyboard references, balanced synth presence and AAC/Opus live-like
conditions. The unchanged grouped keys route improved mean paired per-second
median SNR (reported as SDR, not museval BSS-eval) by 0.59 dB and median paired SI-SDR
by 1.56 dB. Mean SI-SDR rose 6.61 dB (95% track-bootstrap CI +2.31 to +11.82 dB;
19/24 wins), driven by nine near-silent default SW estimates; the other 15 tracks
gain 0.38 dB SDR and 0.68 dB SI-SDR. Active-reference SDR improved 0.65 dB.
See the [audit correction](../../docs/accuracy-claims-corrections.md#pr-59). On all 80 held-out renders (79 upstream songs)
from that test and two subsequent guitar-confirmation cohorts, the
descriptive mean gains were +0.70, +6.84 and +0.74 dB respectively (median
paired SI-SDR +1.13 dB). These are virtual-instrument multitracks rendered
with synthetic room, spill and crowd, not real isolated concert stems.
The proposed dereverb and guitar subtype ensembles did not pass the
prespecified all-metric guitar release gate on independent tests, despite
positive SI-SDR evidence for the subtype ensemble. Keep the existing SW
guitar route. KBS and Pretender official-live overlap checks are stability
diagnostics without ground truth, not accuracy measurements.

See the measured per-item evidence in
`/Volumes/external/music/experiments/accuracy-20261203/separation-sdr/REPORT.md`.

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

Read the completed bundle in [Studio's audio transcription command](audio-transcription.md).

```sh
python -m audio_transcription inspect-stems /path/to/stem-bundle/manifest.json \
  --recording /path/to/recording/manifest.json
```

The local worker, model registry, plan runner, exports, and MVSep batch workflow were migrated
from [rearrange](https://github.com/nonpapfif/rearrange/tree/693dbce80b3fcbf0f94db1ff35622c703ea908da).
The `separate` command uses local inference. Existing Music Copy plans and MVSep resume state
continue through the existing plan and batch entry points.

## Separate with cached Demucs checkpoints

On macOS, this route requires Apple Silicon. From this checkout with FFmpeg available, use the
`demucs` extra with Python 3.12 and set `TORCH_HOME` to the directory whose `hub/checkpoints/`
contains the selected model. The checkpoint is
`955717e8-8726e21a.th` for `htdemucs` and `5c90dfd2-34c22ccb.th` for `htdemucs_6s`.

```sh
TORCH_HOME=/path/to/torch uv run --locked --python 3.12 --extra demucs python -m stem_analysis \
  separate /path/to/runs/recording/manifest.json /path/to/runs/stems \
  --model htdemucs --targets vocals
```

The command runs Demucs on CPU and writes `/path/to/runs/stems/manifest.json` and the aligned
stem bundle. For piano, use `--model htdemucs_6s --targets piano`. Verify the stem and recording
bundles together with `audio_transcription inspect-stems` as shown above. The separate MSST
worker uses its macOS interpreter, with Metal via MPS for backends configured to use it.

For saved plans, MVSep batches, and model maintenance, see the
[local-first plan runner](local-separation.md) and [MVSep batch workflow](mvsep-workflow.md).

## Review legacy layer evidence

Inventory a historical manual map while keeping its labels and review state.

```sh
python -S -m stem_analysis inspect-layer-map /path/to/instrument-map.json
```

The command in `stem_analysis.py` emits JSON on standard output. The local data inventory
references the original imported stems and manual maps.

## Verify

From `studio/`, run `make check`. The offline tests cover timeline validation and bundle
publication with generated audio and an injected separation worker.

```sh
uv run --locked pytest -q tests/test_stem_analysis.py tests/test_bundle.py
```
