# audio-transcription

Estimate notes and playing technique from aligned recordings. Status is on demand.
[recording-timeline](../recording-timeline/README.md) supplies the prepared
audio clock. [stem-analysis](../stem-analysis/README.md) supplies the aligned
audio and machine layer map.

## Execute

Run from this checkout with Python 3.11 or later. Stem validation uses the standard library.
For transcription, install dependencies with `python -m pip install -r requirements.txt`
in your Python environment. The local smoke test used Apple Silicon and Python 3.12.
Keep the complete recording and stem bundles available.

```sh
python -m audio_transcription inspect-stems /path/to/stems/manifest.json \
  --recording /path/to/recording/manifest.json

python -m audio_transcription transcribe /path/to/stems/manifest.json \
  --recording /path/to/recording/manifest.json --stem piano --stem drums \
  --method dsp --output runs/dsp-example

python -m audio_transcription transcribe /path/to/stems/manifest.json \
  --stem piano --method basic-pitch --checkpoint /path/to/nmp.onnx --output runs/basic-pitch-example
```

DSP uses the recording timeline for the note grid, percussion and voice evidence. Basic Pitch
uses an explicit, already installed checkpoint and emits unquantized pitched candidates.
It accepts a matching `--recording` to use the timeline tempo in MIDI. Without it,
MIDI uses 120 BPM to encode elapsed time. Use the exact stem IDs from `inspect-stems`.
The flag `--stem` can be repeated. [Model and pilot inventory](docs/migration-inventory.md)
covers source versions, local checkpoints, TabCNN, Tsumugi, and MuScriptor.

## Entry points

`audio_transcription.py` validates the input bundle and dispatches the selected action.
`stem_transcription.py` uses the extracted note grid, Basic Pitch and source MIDI writer under
`acoustic/`. The optional `musiccopy.transcription` modules provide the isolated worker commands.

## Results

Each selected layer has a `<stem>.notes.json` and `<stem>.mid`. Result `manifest.json` carries
the source and timeline identities, sample clock, separation model evidence, and artifact hashes.
Note timestamps are seconds on the prepared clock. Positions on the original recording require
adding the recording manifest's trim offset. DSP also writes `source.json` for the
[rearrange CLI](../rearrange/README.md). It includes aligned source paths,
bar-level note and technique candidates, and uncertainty. Keep the referenced recording
and stem bundles at the paths recorded in `source.json`, since these can be absolute.

Use a new output directory for each run. Successful runs include `manifest.json`.
The results have `listening_verified: false`. Estimated pitches, transients and effect
measurements require a musical review before they are used as confirmed notation.

## Verify

```sh
python -m unittest discover -s tests
python -m pytest -q checks
```

The second command requires the transcription dependencies, `pytest` and `librosa`.
A previous Basic Pitch smoke test produced identical note JSON and MIDI on macOS and Linux arm64
using the same input bundle and checkpoint.
A generated eight-second chord sequence was prepared by recording-timeline, separated locally by
Demucs, and transcribed by DSP and Basic Pitch. Test a short reviewed excerpt before relying
on a model for difficult passages. The acceptance check compares pitch, onset and release
against the excerpt and records unreviewed notes by stem.
