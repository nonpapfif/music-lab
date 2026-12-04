# Silica Gel — BIG VOID

Recording: 2025 single music video · [source](https://www.youtube.com/watch?v=nej08HFsp7A)

- Source ID: `big-void`
- Audio: `/Volumes/external/music/archive/rearrange/runs/minifreak-separated-20261123/big-void/nej08HFsp7A.webm`
- Audio SHA-256: `4ce73a785b91128061e715d579699456f5878a2b22985092df80d20e0b11bcf0`

## Existing findings

Imported from the prior instrument map. Confidence below follows that map. See the cited evidence for each claim. Human listening was not verified for this import.

- **Intro chord strikes** (confirmed) · 0.95–5.93 s. The piano and keys model labels return near-duplicate tracks. Strong common chord onsets and notes measured on the piano estimate.
- **Lower intro layer** (probable) · 4.82–8.05 s. Separate lower pitches recovered from the synth model output. Broadband correlation with the piano estimate is 0.08 over 5–8 s.

## Prior evidence

- `/Volumes/external/music/archive/rearrange/runs/minifreak-separated-20261123/big-void/source.json`
- `/Volumes/external/music/archive/rearrange/runs/minifreak-separated-20261123/big-void/instrument-map.json`
- `/Volumes/external/music/archive/rearrange/runs/minifreak-separated-20261123/big-void/intro/analysis.json`

## MiniFreak real-target matcher evidence — 2026-12-04

- Analyst: Codex; local VST3 render search, fixed default 48-factory bank, retrieval, legacy
  full-24 and PR 69 adaptive-72. Existing estimated performance MIDI and audio were reused.
  Scores are independent spectral transport (octaves; lower closer) over all five fresh
  reload takes. Estimated stems and prior software patch bounces are separate domains.
  This is neither original-patch identification nor human listening.

- **big-void-keys (0.95–5.93 s)**: retrieval / full / adaptive mean transport 0.203 / 0.182 / 0.163.
  Target: `/Volumes/external/music/archive/rearrange/runs/minifreak-separated-20261123/cases/big-void-keys/reference.wav` (SHA-256 `cb8d685948f004a7216cd4a322b87a104432529522dfc6cf680b94850abff5fa`).
  MIDI: `/Volumes/external/music/archive/rearrange/runs/minifreak-separated-20261123/cases/big-void-keys/phrase.mid` (SHA-256 `95eb4eaeb6df9dca10c6f8f252865d4fbabed2dcf8747f603a9e085ae9a1d363`).
- **big-void-synth (4.82–8.05 s)**: retrieval / full / adaptive mean transport 0.753 / 0.597 / 0.539.
  Target: `/Volumes/external/music/archive/rearrange/runs/minifreak-separated-20261123/cases/big-void-synth/reference.wav` (SHA-256 `d84cddc5dc4cdce5e95dfe0ece42c5316370b44b6a752c119110a2dcf66ce76e`).
  MIDI: `/Volumes/external/music/archive/rearrange/runs/minifreak-separated-20261123/cases/big-void-synth/phrase.mid` (SHA-256 `94c2813bf7db2cf3cee5314136ea616ec06dd1ad4f4cd3075d8aed9eeff3fd6c`).

- Evidence: `/Volumes/external/music/experiments/accuracy-20261203/tone-real-targets/REPORT.md` and `/Volumes/external/music/experiments/accuracy-20261203/tone-real-targets/synth-repeat-scores.json`.
- Confidence: high in the recorded software metrics and saved reloads; low in original
  patch identity, performance MIDI accuracy on commercial stems and perceived tone.
  Independent reviewer and human listening pending. No hardware or preset application.
