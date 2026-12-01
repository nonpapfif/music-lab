# recording-timeline

## Role

Identify the reference recording and define its musical timeline.

## Input

A reference recording or source link, the selected version, and an optional trim range.

## Output

Recording identity and hash, source offsets, and a versioned map of beats, measures, and sections.

The command publishes a new directory containing `audio.flac` and `manifest.json`.
The input is never edited. See [usage and the file contract](usage.md).

## Prepare a reference locally

From this checkout, use Python 3.11 or later and uv.

```sh
uv sync --locked
uv run --locked python -m recording_timeline runs/example --title Example --input /path/to/mix.flac
```

The CLI in `recording_timeline/__main__.py` writes the audio and manifest into the new directory.
Keep the two files together. Each manifest records the exact hash of its own FLAC. Use the
`youtube` and `measurements` extras for source downloads and legacy measurements as described
in [usage](usage.md).

The Music Copy-compatible preparation API is `recording_timeline.legacy.prepare_legacy_audio`.
It preserves the original seek, gain, and encoding settings and emits the historical source fields.
The caller owns its command logs, source discovery, published state and resume policy.

## Verify

Check the manifest with [stem-analysis](../stem-analysis/README.md#inspect-a-recording-timeline).
Run the generated-audio tests and static checks from this checkout.

```sh
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy .
```

On a previous macOS and Linux arm64 smoke fixture, decoded samples, recording ID, and timeline
revision matched across platforms. The FLAC file hashes differed.
