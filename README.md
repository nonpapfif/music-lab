# audio-transcription

## Role

Estimate and review notes, rhythm, and playing technique in a recording.

## Input

A timeline, the reference mix or aligned stems, and optional score evidence.

## Output

Layer-level note and technique candidates, reviewed passages, source MIDI, and unresolved items.

## Inspect a stem bundle

From this repository, run with Python 3.11 or later:

```sh
python -m audio_transcription inspect-stems /path/to/stem-bundle/manifest.json
```

The entry point is `audio_transcription.py`. The command checks the v1 manifest, the FLAC files and their shared sample clock, and the
instrument map JSON. The map must identify the same recording, timeline and source audio on
the prepared audio clock. Each stem needs a layer entry. Other layers may also be present.
Exit status 0 and a JSON manifest on standard output indicate success. The JSON includes
absolute `stem_paths` and preserves model and
listening-review labels. To check the stems against their source recording, pass its
[recording-timeline](https://github.com/nonpapfif/recording-timeline) manifest:

```sh
python -m audio_transcription inspect-stems /path/to/stem-bundle/manifest.json \
  --recording /path/to/recording-bundle/manifest.json
```

The command reads both bundles and reports validation errors on standard error. Transcription
and musical review are separate steps. Run the offline tests with
`python -m unittest discover -s tests`.
