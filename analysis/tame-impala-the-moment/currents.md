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


## Current-master rehearsal package (2026-12-05)

- Source: `/Volumes/external/music/archive/rearrange/runs/minifreak-separated-20261123/the-moment/Mv0oYS-qMcQ.webm`; exact recorded SHA-256 above matched. Decoded retained-input interval: 0–255.413333 s.
- Analyst: Music Lab tools at `e5099c296c12c747834a93f83b2512cb9a203643` (code identical to master `c72a576`; preceding commit appends only a song note). Fresh default SW separation, Basic Pitch/DSP evidence, model-assisted band-live arrangement, calibrated FX measurements and DI-library Nolly proxy match. Codex verified receipts, artifact hashes and score file structures. Reviewer: independent review and human listening pending; no calibrated musical confidence.
- [Draft package](/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/tame-impala-the-moment/README.md) contains guitar/bass TAB (PDF/MusicXML), keys, chord chart, section map, cues and guide. The proposed 4/4, 59.497 BPM grid has 65 bars and uncertain opening downbeat; check whether the felt pulse is at double tempo (~118.994), rather than treating the estimate as confirmed. Only 33 ensemble chord candidates; separate key estimator proposed D major.
- Guitar proxy audition at 92–96 s: reported loss 0.57971 → 0.35447 after reload, not QC equivalence. Nine Mantra window presets retained the estimated fields on readback; no plugin playback verified.
- MiniFreak matching abstained because named synth was not isolated by the default model. Recheck opening chords at 1.82–5.16 s and bent lead at 139.57–144.87 s against the original. Guitar/keys staff has 521 pitched XML events and TAB has 413; inspect instrument-switch/omission consequences before rehearsal.
