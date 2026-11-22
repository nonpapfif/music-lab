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

The command verifies the v1 contract, the prepared audio and timeline hashes, the native FLAC
stream information, the source trim, and the bar and section coordinates. It prints the manifest as
JSON with an absolute `audio_path` for the prepared FLAC. `audio.path` remains relative to the
manifest directory.
`source.identity_basis` says whether `recording_id` identifies the original or the prepared audio.
The command leaves the bundle untouched. Errors are reported on standard error with a nonzero
exit status. Stem separation and layer analysis are outside this command.

Run the offline checks with `python -m unittest discover -s tests`.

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

A successful run publishes a new directory with these files.

| File | Contents |
| --- | --- |
| `manifest.json` | Recording ID, timeline revision, input hash, model identity, and relative paths and hashes for the stems and layer map |
| `stems/*.flac` | Aligned audio with the applied playback gain recorded in the manifest |
| `instrument-map.json` | Layer candidates, per-bar level in prepared-audio seconds, bass ambiguity where applicable, and the mix-minus-selected-stems level |
| `local-worker/` | Local raw output and worker evidence |

The layer map uses unattenuated model output and a mono 22.05 kHz analysis signal.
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
