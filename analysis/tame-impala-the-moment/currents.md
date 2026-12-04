# Tame Impala — The Moment

Recording: Currents · [source](https://www.youtube.com/watch?v=Mv0oYS-qMcQ)

- Source ID: `the-moment`
- Audio: `/Volumes/external/music/archive/rearrange/runs/minifreak-separated-20261123/the-moment/Mv0oYS-qMcQ.webm`
- Audio SHA-256: `25a52a674a4ac5f160ad7f7cd98899fdc9d0da59a98e18487ab72f4e3bb96995`

## Existing findings

Imported from the prior instrument map. Confidence below follows that map. See the cited evidence for each claim. Human listening was not verified for this import.

- **Opening chords** (probable) · 1.82–5.16 s. Chord starts and overlapping pitches from Basic Pitch on separated synth.
- **Instrumental lead** (confirmed) · 139.57–144.87 s. SW Fixed other isolated the 750–1900 Hz lead band within 0.2 dB of the mixture while reducing 35–180 Hz by 40 dB. Harmonic groups and note estimates on the separated signal inform MIDI. Bent notes and overlaps are approximate.

## Prior evidence

- `/Volumes/external/music/archive/rearrange/runs/minifreak-separated-20261123/the-moment/source.json`
- `/Volumes/external/music/archive/rearrange/runs/minifreak-separated-20261123/the-moment/instrument-map.json`
- `/Volumes/external/music/archive/rearrange/runs/minifreak-separated-20261123/the-moment/intro/analysis.json`
- `/Volumes/external/music/archive/rearrange/runs/minifreak-separated-20261123/the-moment/lead/analysis.json`

## MiniFreak real-target matcher evidence — 2026-12-04

- Analyst: Codex; local VST3 render search, fixed default 48-factory bank, retrieval, legacy
  full-24 and PR 69 adaptive-72. Existing estimated performance MIDI and audio were reused.
  Scores are independent spectral transport (octaves; lower closer) over all five fresh
  reload takes. Estimated stems and prior software patch bounces are separate domains.
  This is neither original-patch identification nor human listening.

- **moment-keys (1.82–5.16 s)**: retrieval / full / adaptive mean transport 0.677 / 0.202 / 0.544.
  Target: `/Volumes/external/music/archive/rearrange/runs/minifreak-separated-20261123/cases/moment-keys/reference.wav` (SHA-256 `f159021068f6513ef8faf244528206091ca518b9692ca02e3e74629b98f650cc`).
  MIDI: `/Volumes/external/music/archive/rearrange/runs/minifreak-separated-20261123/cases/moment-keys/phrase.mid` (SHA-256 `c82310a5d5f5316d6500cb5d763e19c7c4ed12c77ef9fa9dbc724a92c285d533`).
- **moment-lead (139.57–144.87 s)**: retrieval / full / adaptive mean transport 0.556 / 0.531 / 0.125.
  Target: `/Volumes/external/music/archive/rearrange/runs/minifreak-separated-20261123/cases/moment-lead/reference.wav` (SHA-256 `712c29a86117e6515e704bbe038a4b5ca60ca10fd4762c9bc0f7bfc709eae335`).
  MIDI: `/Volumes/external/music/archive/rearrange/runs/minifreak-separated-20261123/cases/moment-lead/phrase.mid` (SHA-256 `75841f296dd074876cac601cae4687d4e3d02cd969ff9ad27f1d600dd5539912`).

- Evidence: `/Volumes/external/music/experiments/accuracy-20261203/tone-real-targets/REPORT.md` and `/Volumes/external/music/experiments/accuracy-20261203/tone-real-targets/synth-repeat-scores.json`.
- Confidence: high in the recorded software metrics and saved reloads; low in original
  patch identity, performance MIDI accuracy on commercial stems and perceived tone.
  Independent reviewer and human listening pending. No hardware or preset application.
