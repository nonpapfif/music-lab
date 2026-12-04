# Official HIGE DANdism — Pretender

[Official live video](https://www.youtube.com/watch?v=h8rZAMiRTTo) · original video time 3:30–3:51.
External source: `/Volumes/external/minifreak/pretender-live-h8rZAMiRTTo/work/live.webm`. Full source SHA-256: `408bd1385549386dd12033f6877a28077d43d53c13940cf5eeccfd5f75e2b3f0`.

## Synth modulation

The earlier analysis compared partial envelopes and pitch in the live mix and separated estimates. It found fast amplitude or timbre modulation during a held note and two mid-phrase clusters. The midpoint of modulation onset on the ending synth estimate was 228.965 s. The measurement cannot distinguish level modulation, filter motion, layering or drive with certainty. Human listening was not recorded.

Evidence: `/Volumes/external/minifreak/pretender-live-h8rZAMiRTTo/effects.json`. Separated target: `/Volumes/external/minifreak/pretender-live-h8rZAMiRTTo/Live synth.flac`.

## MiniFreak real-target matcher evidence — 2026-12-04

- Analyst: Codex; local VST3 render search, fixed default 48-factory bank, retrieval, legacy
  full-24 and PR 69 adaptive-72. Existing estimated performance MIDI and audio were reused.
  Scores are independent spectral transport (octaves; lower closer) over all five fresh
  reload takes. Estimated stems and prior software patch bounces are separate domains.
  This is neither original-patch identification nor human listening.

The archived source path has moved from `/Volumes/external/minifreak` to
`/Volumes/external/music/minifreak`. The original MV excerpt or live video SHA-256
was rechecked and matches the identity above. The corresponding older practice
bounce is a custom MiniFreak V software target, not hardware.

- **pretender-live-stem (archived phrase)**: retrieval / full / adaptive mean transport 0.768 / 0.326 / 0.219.
  Target: `/Volumes/external/music/minifreak/pretender-live-h8rZAMiRTTo/Live synth.flac` (SHA-256 `9fa05937e80321c2efb128c0ca6d26d186e596e8e16b1a5224f2bd2cff246cc2`).
  MIDI: `/Volumes/external/music/minifreak/pretender-live-h8rZAMiRTTo/performance-articulation/Pretender Live.mid` (SHA-256 `4ebb63f11de578df7e847b979de189dfdc969e69abc6234d73e45698af3d5d74`).
- **pretender-live-render (archived phrase)**: retrieval / full / adaptive mean transport 0.327 / 0.172 / 0.315.
  Target: `/Volumes/external/music/minifreak/pretender-live-h8rZAMiRTTo/performance-articulation/Pretender Live.wav` (SHA-256 `7b76374e63091d8bd8be0394bcf98c6ab96d7e6aa742f0caca0f410c6b29d0e6`).
  MIDI: `/Volumes/external/music/minifreak/pretender-live-h8rZAMiRTTo/performance-articulation/Pretender Live.mid` (SHA-256 `4ebb63f11de578df7e847b979de189dfdc969e69abc6234d73e45698af3d5d74`).

- The saved companion preset SHA matches its old verification; reopening twice on current
  MiniFreak V yields mean transport .0344 octave, peak agreement .9650, versus adaptive
  .3151/.8903. This is a privileged software replay floor, not an eligible search candidate.
- Evidence: `/Volumes/external/music/experiments/accuracy-20261203/tone-real-targets/REPORT.md` and `/Volumes/external/music/experiments/accuracy-20261203/tone-real-targets/synth-repeat-scores.json`.
- Confidence: high in the recorded software metrics and saved reloads; low in original
  patch identity, performance MIDI accuracy on commercial stems and perceived tone.
  Independent reviewer and human listening pending. No hardware or preset application.
