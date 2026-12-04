# Mac DeMarco — Chamber of Reflection

Recording: Salad Days · [source](https://macdemarco.bandcamp.com/track/chamber-of-reflection-2)

- Source ID: `chamber-of-reflection`
- Audio: `/Volumes/external/music/archive/rearrange/runs/minifreak-separated-20261123/chamber-of-reflection/785954508.mp3`
- Audio SHA-256: `e620f6f5a203a54a251f4d9685dd8db4e1fea0cfd9ffeeedfaba383d39cd9454`

## Existing findings

Imported from the prior instrument map. Confidence below follows that map. See the cited evidence for each claim. Human listening was not verified for this import.

- **Intro lead** (confirmed) · 7.36–11.19 s. Independent upper partials from targeted extraction of SW Fixed keyboard residual; f0 approximated.
- **Organ-like accompaniment** (probable) · 7.34–11.17 s. Held pitches in SW Fixed keyboard residual with upper lead partials suppressed. Harmonics overlap; not a clean isolated reference.

## Prior evidence

- `/Volumes/external/music/archive/rearrange/runs/minifreak-separated-20261123/chamber-of-reflection/source.json`
- `/Volumes/external/music/archive/rearrange/runs/minifreak-separated-20261123/chamber-of-reflection/instrument-map.json`
- `/Volumes/external/music/archive/rearrange/runs/minifreak-separated-20261123/chamber-of-reflection/intro/analysis.json`

## MiniFreak real-target matcher evidence — 2026-12-04

- Analyst: Codex; local VST3 render search, fixed default 48-factory bank, retrieval, legacy
  full-24 and PR 69 adaptive-72. Existing estimated performance MIDI and audio were reused.
  Scores are independent spectral transport (octaves; lower closer) over all five fresh
  reload takes. Estimated stems and prior software patch bounces are separate domains.
  This is neither original-patch identification nor human listening.

- **chamber-lead (7.36–11.19 s)**: retrieval / full / adaptive mean transport 0.180 / 0.138 / 0.224.
  Target: `/Volumes/external/music/archive/rearrange/runs/minifreak-separated-20261123/cases/chamber-lead/reference.wav` (SHA-256 `cd7d267753c6e4ab7c9265dad0e11a28c54834773baf198e5fe431c5fe3ea598`).
  MIDI: `/Volumes/external/music/archive/rearrange/runs/minifreak-separated-20261123/cases/chamber-lead/phrase.mid` (SHA-256 `b15653b3319138fa73ebfb9da11c922c11b5790cddbac9c52e4e4ff06ae5571c`).
- **chamber-organ (7.34–11.17 s)**: retrieval / full / adaptive mean transport 0.385 / 0.402 / 0.348.
  Target: `/Volumes/external/music/archive/rearrange/runs/minifreak-separated-20261123/cases/chamber-organ/reference.wav` (SHA-256 `ffeef76ef8fb9cfb115be5ef7c5c7130d1b19d0ac019a1c7f393ff7afceb2f50`).
  MIDI: `/Volumes/external/music/archive/rearrange/runs/minifreak-separated-20261123/cases/chamber-organ/phrase.mid` (SHA-256 `e20543d0bf091e8c465d8f20efa5257ad101c7d9049d8d6510550ea2eb468524`).

- Evidence: `/Volumes/external/music/experiments/accuracy-20261203/tone-real-targets/REPORT.md` and `/Volumes/external/music/experiments/accuracy-20261203/tone-real-targets/synth-repeat-scores.json`.
- Confidence: high in the recorded software metrics and saved reloads; low in original
  patch identity, performance MIDI accuracy on commercial stems and perceived tone.
  Independent reviewer and human listening pending. No hardware or preset application.
