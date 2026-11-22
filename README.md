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
