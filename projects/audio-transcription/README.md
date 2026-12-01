# audio-transcription

Estimate notes and playing technique from aligned recordings. Status is on demand.
[recording-timeline](https://github.com/nonpapfif/recording-timeline) supplies the prepared
audio clock. [stem-analysis](https://github.com/nonpapfif/stem-analysis) supplies the aligned
audio and machine layer map.

## Execute

Run from this checkout with Python 3.11 or later. Stem validation uses the standard library.
Transcription uses `requirements.txt`. The local smoke test used Apple Silicon and Python 3.12.

```sh
python -m audio_transcription inspect-stems /path/to/stems/manifest.json \
  --recording /path/to/recording/manifest.json

python -m audio_transcription transcribe /path/to/stems/manifest.json \
  --recording /path/to/recording/manifest.json --stem piano --stem drums \
  --method dsp --output runs/dsp-example

python -m audio_transcription transcribe /path/to/stems/manifest.json \
  --stem piano --checkpoint /path/to/nmp.onnx --output runs/basic-pitch-example
```

DSP uses the recording timeline for the note grid, percussion and voice evidence. Basic Pitch
uses an explicit, already installed checkpoint and emits unquantized pitched candidates.
It accepts a matching `--recording` to use the timeline tempo in MIDI. Without it,
MIDI uses 120 BPM to encode elapsed time. Use the exact stem IDs from `inspect-stems`.
The flag `--stem` can be repeated. [Model and pilot inventory](docs/migration-inventory.md)
covers source versions, local checkpoints, TabCNN, Tsumugi, and MuScriptor.

## Run local transcription in Docker

From this checkout, build the Linux CLI image. Use the complete recording and stem bundle
directories from the earlier steps. The output directory specified by each transcription
command is new, and its parent exists on the host.

```sh
docker build --build-context arrangement_src=../rearrange -t audio-transcription:local .
docker run --rm --network none \
  --mount type=bind,src=/path/to/runs/recording,dst=/recording,readonly \
  --mount type=bind,src=/path/to/runs/stems,dst=/stems,readonly \
  audio-transcription:local inspect-stems /stems/manifest.json \
  --recording /recording/manifest.json

docker run --rm --network none \
  --mount type=bind,src=/path/to/runs/recording,dst=/recording,readonly \
  --mount type=bind,src=/path/to/runs/stems,dst=/stems,readonly \
  --mount type=bind,src=/path/to/runs,dst=/output \
  audio-transcription:local transcribe /stems/manifest.json \
  --recording /recording/manifest.json --stem vocals --method dsp --output /output/dsp-example
```

For Basic Pitch, add
`--mount type=bind,src=/path/to/nmp.onnx,dst=/models/nmp.onnx,readonly` before the image name.
Use `--method basic-pitch --checkpoint /models/nmp.onnx` and a fresh output directory.
Check the output manifest, note JSON and MIDI on the host. The DSP arrangement source can
refer to absolute paths inside the container. Use the same mount paths for downstream tools
that resolve those references. Use the isolated host environments in the migration inventory
for the legacy model and score-verification commands.

In the Linux arm64 smoke test, Basic Pitch produced identical note JSON and MIDI on macOS
and Linux when both used the same input bundle and checkpoint.

The offline test image includes the existing standard-library and transcription suites.

```sh
docker build --build-context arrangement_src=../rearrange --target test -t audio-transcription:test .
docker run --rm --network none audio-transcription:test
```

## Entry points

`audio_transcription.py` validates the input bundle and dispatches the selected action.
`stem_transcription.py` uses the extracted note grid, Basic Pitch and source MIDI writer under
`acoustic/`. The optional `musiccopy.transcription` and `musiccopy.verification` modules
keep the previous isolated worker commands.

## Results

Each selected layer has a `<stem>.notes.json` and `<stem>.mid`. Result `manifest.json` carries
the source and timeline identities, sample clock, separation model evidence, and artifact hashes.
Note timestamps are seconds on the prepared clock. Positions on the original recording require
adding the recording manifest's trim offset. DSP also writes `source.json` for the
[rearrange CLI](https://github.com/nonpapfif/rearrange). It includes aligned source paths,
bar-level note and technique candidates, and uncertainty. Keep the matching recording and stem
bundles with any source file that references them.

Use a new output directory for each run. Successful runs include `manifest.json`.
The results have `listening_verified: false`. Estimated pitches, transients and effect
measurements require a musical review before they are used as confirmed notation.

## Verify

```sh
python -m unittest discover -s tests
python -m pytest -q checks
```

The second command requires the transcription dependencies, `pytest` and `librosa`.
A generated eight-second chord sequence was prepared by recording-timeline, separated locally by
Demucs, and transcribed by DSP and Basic Pitch. Test a short reviewed excerpt before relying
on a model for difficult passages. The acceptance check compares pitch, onset and release
against the excerpt and records unreviewed notes by stem.


## Local learning and monitoring

Compare existing note extractors on known MIDI renders and separate reviewed live passages. Keep pitches, timing and technique evidence distinct.
This on-demand CLI has no persistent job counter. The [music dashboard](http://127.0.0.1:3000/d/music-projects) shows the observation scope.
See the [local evaluation plan](</Users/elsholtzia/Projects/Project Index/Projects/music-local-learning.md>) for the acceptance criteria.
