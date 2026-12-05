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


## Current-master rehearsal package (2026-12-05)

- Source: `/Volumes/external/music/archive/rearrange/runs/minifreak-separated-20261123/chamber-of-reflection/785954508.mp3`; the exact recorded SHA-256 above matched. Scope: retained-input clock, 0–231.723719 s.
- Analyst: Music Lab tools at `c72a5764a8c5b6728a95ed444ce169bb2bdc0add` (fresh default SW separation, Basic Pitch/DSP evidence, model-assisted band-live arrangement, calibrated FX measurements and DI-library Nolly proxy match); Codex verified the evidence receipts, artifact hashes, and score file structures. Reviewer: independent review and human listening pending; confidence in source identity and file integrity, not calibrated musical confidence.
- [Draft package](/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/mac-demarco-chamber-of-reflection/README.md) contains guitar and bass TAB (PDF/MusicXML), keyboard parts, chord and section candidates, cues and synthesized guide. The proposed grid is 131.033 BPM, 4/4, with uncertain opening downbeat; 128 bars, only 45 ensemble chord candidates. The separate key estimator proposed G major; both timing and harmony require listening.
- Guitar proxy audition at retained 192–196 s: reported loss 0.57915 → 0.50686 after reload; this is not QC hardware equivalence or original FX identification. Eight Mantra audition templates were built from window candidates with exact serialized-field readback; playback pending.
- MiniFreak matching abstained because the default six-source model did not isolate synth. Earlier lead and organ extraction evidence remains applicable only to its cited intro interval, not independent proof of the full-song keyboard transcription. Verify the intro's overlapping lines, sparse chord chart and guitar/keys switches by ear; no prior preset changed.

## Section-specific MiniFreak auditions (2026-12-05)

- Same retained recording SHA-256 `e620f6f5a203a54a251f4d9685dd8db4e1fea0cfd9ffeeedfaba383d39cd9454`; prepared audio `/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/mac-demarco-chamber-of-reflection/agent/recording/20261204T170746228069/bundle/audio.flac` (SHA-256 `7106859f1e67997c49760f79a0c92fa21e71effee4408a387f2fa3c6265a5fd3`).
- Analyst: Codex local automated evidence; full-song Mega-53 named output separation (model SHA-256 `fdc3451adf207dec813102f3e213c4031870eb2c9939eab6c36d33256ff250b5`); exact prepared clock and raw output hashes checked. Basic Pitch estimated MIDI, not a verified performance.
- Screen: 1/38 fixed six-second named synth windows rejected for low level or same-sample overlap with a non-keyboard model output. This does not establish source absence or purity.
- [Selection and source receipts](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/mac-demarco-chamber-of-reflection/screen.json); [Korean audition list](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/mac-demarco-chamber-of-reflection/LISTEN-KO.md); [round report](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/REPORT.md).
- Default full matcher and the PR69 opt-in adaptive mode use the same estimated phrase and frozen default factory bank; failed/unrun modes retained as unavailable. Machine metrics are distance to estimated audio, not original-patch truth.
- Prepared 6–12 s, Intro candidate, Mega label synth, -22.6 dBFS (-5.3 dB relative), 24 estimated note spans: full=complete, adaptive=complete. Audition starting point: FeinerStrings (Strings, adaptive), spectral transport 0.459 octaves; [new preset copy](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/mac-demarco-chamber-of-reflection/patches/section-01-adaptive.vstpreset).
- Prepared 6–12 s, Intro candidate, Mega label organ, -23.6 dBFS (-6.3 dB relative), 17 estimated note spans: full=complete, adaptive=complete. Audition starting point: FeinerStrings (Strings, adaptive), spectral transport 0.250 octaves; [new preset copy](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/mac-demarco-chamber-of-reflection/patches/section-02-adaptive.vstpreset).
- [Reload and candidate hashes](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/mac-demarco-chamber-of-reflection/evaluation.json).
- Confidence: low for actual source/patch identity; machine audition candidates only. Reviewer and human listening pending, no hardware import/transfer or existing preset change.
