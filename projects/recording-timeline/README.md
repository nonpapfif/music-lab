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

Run `uv run --locked python -m recording_timeline runs/example --title Example --input /path/to/mix.flac`.
The CLI in `recording_timeline/__main__.py` writes the audio and manifest into the new directory.
Verify with `uv run --locked pytest -q` and check the manifest with `stem_analysis inspect-timeline`.

The Music Copy-compatible preparation API is `recording_timeline.legacy.prepare_legacy_audio`.
It preserves the original seek, gain, and encoding settings and emits the historical source fields.
The caller owns its command logs, source discovery, published state and resume policy.

## Prepare a local recording in Docker

From this checkout, build the Linux CLI image. Mount the folder containing the input as
read-only and create the host output folder before running the command.

```sh
docker build --build-context arrangement_src=../rearrange -t recording-timeline:local .
mkdir -p /path/to/runs
docker run --rm --network none \
  --mount type=bind,src=/path/to/input,dst=/input,readonly \
  --mount type=bind,src=/path/to/runs,dst=/output \
  recording-timeline:local /output/recording --title Example --input /input/mix.flac
```

Check `/path/to/runs/recording/manifest.json` and `audio.flac`. Keep the two files together.
Each manifest records the exact hash of its own FLAC. On the Linux arm64 smoke fixture, the
decoded samples, recording ID, and timeline revision matched the native macOS run and the
FLAC file hashes differed. Use the native `youtube` and `measurements` extras for source
downloads and legacy measurements.

Run the existing generated-audio tests offline.

```sh
docker build --build-context arrangement_src=../rearrange --target test -t recording-timeline:test .
docker run --rm --network none recording-timeline:test
```


## Local learning and monitoring

Measure beat and downbeat errors against generated rhythms with a known clock. Preserve the baseline and source-to-output sample offsets.
This on-demand CLI has no persistent job counter. The [music dashboard](http://127.0.0.1:3000/d/music-projects) shows the observation scope.
See the [local evaluation plan](</Users/elsholtzia/Projects/Project Index/Projects/music-local-learning.md>) for the acceptance criteria.
