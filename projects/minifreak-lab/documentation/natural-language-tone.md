# Generate a tone from a short description

The parser matches a fixed Korean and English vocabulary for bass, lead, pluck, and pad.
It flags unsupported spans, conflicting requests, ambiguous families, and unresolved negation.
Recognized terms still need directional evidence from the matching family and a separate final render.

## Measured directions

The local [calibration report](/Users/elsholtzia/Music/minifreak-lab/outputs/tone-run-20261108t172550z/calibration.json) records
192 successful renders. The table includes only directions whose three-repeat ranges separated
from the dry baseline at both tested pitches.

| Family | Brightness | Attack | Release | Reverb |
| --- | --- | --- | --- | --- |
| Bass | Brighter or darker | Slower | Longer or shorter | Add reverb |
| Lead | Brighter or darker | Slower | Longer or shorter | Add reverb |
| Pluck | Brighter | Slower | Inconclusive | Add reverb |
| Pad | Brighter or darker | Faster or slower | Longer or shorter | Add reverb |

The parser recognizes `dry`, but this run supports only adding reverb from a dry baseline.
The available directions are relative to one baseline per family at two MIDI pitches and one
velocity. Brightness uses spectral centroid, attack uses the RMS rise time, release uses the
post-note-off decay, and reverb uses tail energy. The results describe this plugin and protocol.
Absolute targets, other settings or notes, and subjective sound matching are outside the evidence.

## Run a request

Use a new output path. This command uses the local measured run. For a fresh checkout,
generate calibration using the [supervisor guide](tone-supervisor.md).

```sh
uv run python -m minifreak_lab.tone generate \
  --plan outputs/tone-run-20261108t172550z/plan/plan.json \
  --calibration outputs/tone-run-20261108t172550z/calibration.json \
  --prompt 'dark bass' \
  --out outputs/my-dark-bass
```

The generator chooses evidence-backed changes and checks the combined candidate at both
pitches. Each requested attribute must move in the intended direction against its family baseline.
See the [calibration protocol](tone-milestone.md) and the [supervisor guide](tone-supervisor.md).

## Inspect the result

- `intent.json` records the interpreted request and diagnostic spans.
- `manifest.json` records the result, settings, measurements, and file hashes.
- A successful result includes `preset.json`, `template.native`, and `parameters.json` for
  editing and reconstruction.
- `preset.mnfx` is the MiniFreak V import archive. `preset.vstpreset` is the VST host state.
- `preview.wav` is a fresh render of the final candidate.

The `generated` status covers the measured requirements and mechanical reload checks. Listening
approval, standalone import of that specific archive, and hardware transfer require separate checks.

## Local examples

The run produced measured drafts for [dark bass](/Users/elsholtzia/Music/minifreak-lab/outputs/tone-run-20261108t172550z/tones/bass/manifest.json),
[longer-release lead](/Users/elsholtzia/Music/minifreak-lab/outputs/tone-run-20261108t172550z/tones/lead/manifest.json),
[slower-attack pluck](/Users/elsholtzia/Music/minifreak-lab/outputs/tone-run-20261108t172550z/tones/pluck/manifest.json), and
[shorter-release pad](/Users/elsholtzia/Music/minifreak-lab/outputs/tone-run-20261108t172550z/tones/pad/manifest.json).
A separate [dark, slow-attack bass draft](/Users/elsholtzia/Music/minifreak-lab/outputs/tone-additional-acceptance-20261109/compound-bass/manifest.json)
passed both measured directions at both pitches. These local results are outside Git.

## Language boundary

These JSON assets carry literal Korean as functional data for the bilingual parser:

- `minifreak_lab/data/tone-vocabulary.json` contains recognized Korean terms and phrases.
- `minifreak_lab/data/tone-protocol.json` freezes bilingual acceptance inputs before rendering.
- `tests/data/tone-intent.json` contains Korean parser fixtures and expected span evidence.

Keep these literals intact for matching and span validation. Repository prose is English.
