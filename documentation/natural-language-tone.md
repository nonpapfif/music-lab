# Generate a tone from a short description

The parser handles a limited Korean and English vocabulary for bass, lead, pluck, and pad.
Supported attributes are relative brightness, attack speed, release length, and reverb presence.
It records conflicts, unsupported text, and ambiguity. A recognized term still needs
directional evidence from the matching family and a separate final render.

## Run a request

Use the plan and `calibration.json` from a completed calibration stage. Use a new output path.

```sh
uv run python -m minifreak_lab.tone generate \
  --plan outputs/tone-run-RUN_ID/plan/plan.json \
  --calibration outputs/tone-run-RUN_ID/calibration.json \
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

## Language boundary

These JSON assets carry literal Korean as functional data for the bilingual parser:

- `minifreak_lab/data/tone-vocabulary.json` contains recognized Korean terms and phrases.
- `minifreak_lab/data/tone-protocol.json` freezes bilingual acceptance inputs before rendering.
- `tests/data/tone-intent.json` contains Korean parser fixtures and expected span evidence.

Keep these literals intact for matching and span validation. Repository prose is English.
