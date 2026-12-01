# recording-timeline

## Role

Identify the reference recording and define its musical timeline.

## Input

A reference recording or source link, the selected version, and an optional trim range.

## Output

Recording identity and hash, source offsets, and a versioned map of beats, measures, and sections.

The command publishes a new directory containing `audio.flac` and `manifest.json`.
The input is never edited. See [usage and the file contract](recording-timeline-usage.md).

## Prepare a reference locally

From `studio/`, use Python 3.11 or later and uv. The subshell selects a separate environment
for timeline dependencies. To use an existing Studio environment, run the timeline command
with that environment's Python.

```sh
(
  export UV_PROJECT_ENVIRONMENT="$PWD/environments/timeline"
  uv sync --locked --no-default-groups &&
    uv run --locked --no-default-groups python -m recording_timeline runs/example \
      --title Example --input /path/to/mix.flac
)
```

The CLI in `recording_timeline/__main__.py` writes the audio and manifest into the new directory.
Keep the two files together. Each manifest records the exact hash of its own FLAC. Use the
`youtube` and `measurements` extras for source downloads and legacy measurements as described
in [usage](recording-timeline-usage.md).

The Music Copy-compatible preparation API is `recording_timeline.legacy.prepare_legacy_audio`.
It preserves the original seek, gain, and encoding settings and emits the historical source fields.
The caller owns its command logs, source discovery, published state and resume policy.
The editable Studio package includes the timeline and its shared acoustic modules.
After syncing, its interpreter can run `python -m recording_timeline` from another directory.

## Verify

Check the manifest with [stem-analysis](../../projects/stem-analysis/README.md#inspect-a-recording-timeline).
Run the generated-audio tests and static checks from `studio/`. These commands use the Studio
development environment selected in your shell, or `.venv` by default.

```sh
uv run --locked pytest -q tests/test_recording_timeline.py
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy .
```

On a previous macOS and Linux arm64 smoke fixture, decoded samples, recording ID, and timeline
revision matched across platforms. The FLAC file hashes differed.
