# Official HIGE DANdism — Pretender

[Official MV](https://www.youtube.com/watch?v=TQ8WlA2GXbk) · original video time 3:29–3:49.
The excerpt is stored at `/Volumes/external/minifreak/pretender-20261121T030559Z/source/mv209-229.flac`. SHA-256 `ebe00ee54574c62588019405297cb4e17f3af8437a2ff2da50890839380e483e`.

## MiniFreak oscillator match

The earlier render search scored 23 OSC1 engines and selected VAnalog. The normalized controls were Detune 0.77049, Shape 0.55240 and Wave 0.50856. Three fresh preset loads gave a median fit distance of 0.3166 and a held-out distance of 0.4695. Lower is closer under this metric.

The experiment muted OSC2 and effects. It used estimated MIDI from a separated target. The original synth and patch remain unidentified. Human listening is pending.

Evidence: `/Volumes/external/minifreak/pretender-20261121T030559Z/delivery/REPORT.md` and `/Volumes/external/minifreak/pretender-20261121T030559Z/source/source.json`.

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

- **pretender-mv-stem (archived phrase)**: retrieval / full / adaptive mean transport 0.583 / 0.330 / 0.108.
  Target: `/Volumes/external/music/minifreak/pretender-20261121T030559Z/source/synth209-229.wav` (SHA-256 `4df1ec293317654d2925c7d90616aba99815f8fb51d6a6b30a5cd8f9ee41c02e`).
  MIDI: `/Volumes/external/music/minifreak/pretender-20261121T030559Z/performance-v6/Pretender.mid` (SHA-256 `2930925c789a07e70632cb2cde4b4d2a536860b7e1c62f20b77214143613b41f`).
- **pretender-mv-render (archived phrase)**: retrieval / full / adaptive mean transport 0.259 / 0.254 / 0.249.
  Target: `/Volumes/external/music/minifreak/pretender-20261121T030559Z/performance-v6/Pretender.wav` (SHA-256 `e7b173da55b570f17d927128f89368ecfc0089ae6df85887555c626ab94330fe`).
  MIDI: `/Volumes/external/music/minifreak/pretender-20261121T030559Z/performance-v6/Pretender.mid` (SHA-256 `2930925c789a07e70632cb2cde4b4d2a536860b7e1c62f20b77214143613b41f`).

- The colocated saved companion patch and MIDI reopened twice on current MiniFreak V: mean
  transport .0443 octave, peak agreement .9323, versus adaptive .2493/.8545. The older
  preset has no explicit saved hash receipt, so exact companion provenance is not proven.
- Evidence: `/Volumes/external/music/experiments/accuracy-20261203/tone-real-targets/REPORT.md` and `/Volumes/external/music/experiments/accuracy-20261203/tone-real-targets/synth-repeat-scores.json`.
- Confidence: high in the recorded software metrics and saved reloads; low in original
  patch identity, performance MIDI accuracy on commercial stems and perceived tone.
  Independent reviewer and human listening pending. No hardware or preset application.
