# Penthouse — 123

Recording: official-mv · [source](https://www.youtube.com/watch?v=m4yCXpCiXpk)

- Source ID: `penthouse-123-official-mv-m4yCXpCiXpk`
- Audio: `/Volumes/external/music/archive/music-copy-lab/runs/penthouse-123/input.flac`
- Audio SHA-256: `e8eb1df445e8667b9de0ff03076d4518e8912cd89f5f1cdb9ef14005ed11091d`
- Retained source interval: 0–217.68 s.

## Existing findings

Imported from the prior instrument map. Confidence below follows that map. See the cited evidence for each claim. Human listening was not verified for this import.

- **vocals** (confirmed). Official artist vocal recording. [Evidence](https://www.youtube.com/watch?v=m4yCXpCiXpk)
- **drums** (probable). Candidate only; track-specific recording credit not verified. [Evidence](https://www.youtube.com/watch?v=m4yCXpCiXpk)
- **bass** (probable). Candidate only; track-specific recording credit not verified. [Evidence](https://www.youtube.com/watch?v=m4yCXpCiXpk)
- **guitar** (probable). Candidate only; track-specific recording credit not verified. [Evidence](https://www.youtube.com/watch?v=m4yCXpCiXpk)
- **piano** (probable). Candidate only; track-specific recording credit not verified. [Evidence](https://www.youtube.com/watch?v=m4yCXpCiXpk)
- **wind** (probable). Candidate only; track-specific recording credit not verified. [Evidence](https://www.youtube.com/watch?v=m4yCXpCiXpk)

## Prior evidence

- `/Volumes/external/music/archive/music-copy-lab/runs/kanden-penthouse-fresh-20261020/PENTHOUSE_123/source.json`
- `/Volumes/external/music/archive/music-copy-lab/runs/kanden-penthouse-fresh-20261020/PENTHOUSE_123/analysis.json`
- `/Volumes/external/music/archive/music-copy-lab/runs/kanden-penthouse-fresh-20261020/PENTHOUSE_123/instrument-map.json`

## Open questions

- Instrument candidates await explicit exploratory extraction authorization.
- Music boundaries and audible regions not listening reviewed.

## Vocal FX measurement candidates (2026-12-03)

- Stem: `/Volumes/external/music/archive/music-copy-lab/runs/kanden-penthouse-fresh-20261020/local/PENTHOUSE_123/bs-roformer-sw-fixed-installed/vocals.flac` (SHA-256 `2632bb3a6182d917ef1e70b8d4e3aa424975b6af03b5c2331ec31db814c98f24`).
- Matched recording source: `/Volumes/external/music/archive/music-copy-lab/runs/penthouse-123/input.flac`; source manifest `/Volumes/external/music/archive/music-copy-lab/runs/kanden-penthouse-fresh-20261020/PENTHOUSE_123/source.json`.
- Analyst: Codex, local 16 kHz stereo measurements and corrected schema-3 calibration (SHA-256 `11f8dc3db08d547f10294314140b879834a5d14d58b25749f67affe01053b44b`). Prior candidates are archived; this revision uses validated AU EQ labels and joint harmony mode/interval evidence.
- These are provisional recreation settings, not identified original FX or replacements for prior rehearsal presets.
- Times below start at the first sample of the retained recording.
- Two 16-second windows selected by highest stem RMS in each half; section labels are not listening-verified.

| Prepared time (s) | Signal measurements | Mantra starting candidate | Evidence |
| --- | --- | --- | --- |
| 32.0–48.0 | Side/mid -10.4 dB; best coherent lag 118 ms (prominence 0.010) | No positive model decision; dry comparison candidate only | [JSON](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/penthouse-123/official-mv/energy-window-1.json) · [Preset](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/penthouse-123/official-mv/energy-window-1.xml) |
| 124.0–140.0 | Side/mid -6.1 dB; best coherent lag 244 ms (prominence 0.018) | No positive model decision; dry comparison candidate only | [JSON](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/penthouse-123/official-mv/energy-window-2.json) · [Preset](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/penthouse-123/official-mv/energy-window-2.xml) |

- Confidence: low on original-song FX attribution; [corrected controlled-render report](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/REPORT.md) documents separated-domain misses, exact harmony ambiguity and weak correction controls. A lag is not a confirmed echo; no positive decision is not evidence of absence.
- Reviewer: automated exact field read-back through `build_mantra` on the legacy template and all 21 candidate dictionaries on a current 1.2.1 template. Real-song AU playback and human listening remain pending.

## Rehearsal package candidates (2026-12-05)

- Source: `/Volumes/external/music/archive/music-copy-lab/runs/penthouse-123/input.flac`; SHA-256 `e8eb1df445e8667b9de0ff03076d4518e8912cd89f5f1cdb9ef14005ed11091d`.
- Source interval: 0.0–217.67548752834466 s (original-input seconds).
- Analyst: Music Lab tools; Codex evidence review. Method: fresh default studio separation, model-assisted band-live arrangement and local tone candidate stages at commit `c72a5764a8c5b6728a95ed444ce169bb2bdc0add`. No paid API or hardware.
- Confidence: uncalibrated machine candidates; reviewer pending; human listening not verified; song agent exit 2.
- Package: [rehearsal](/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/penthouse-123/rehearsal); [evidence](/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/penthouse-123/rehearsal/evidence.md).
- Stage results: arrangement=complete; dsp=complete; guitar_fx=complete; guitar_tone=complete; harmony=complete; key=complete; notes=complete; recording=complete; refined_sections=complete; sections=complete; separation=complete; synth_tone=unconfirmed; vocal_fx=complete.
- Open questions: source musical boundaries, beat and chord labels, separated instrument presence/bleed, pitch and fingering accuracy, live switching and tone fit. See the package checklist.

## Sounding keyboard geometry correction (2026-12-05)

- Codex reviewed the same prepared score, not new audio. At generated m.17 offset 7200, three lower pitches (45, 52, 57) sound with five held upper pitches (62, 64, 66, 71, 73). Counting held notes changes the dedicated Keys part's over-six-pitch positions from 193 to 225, with zero static level-3 two-hand failures. It is a regular keyboard part; the six-voice count is a transfer check, not evidence of impossible assigned polyphony.
- [Corrected geometry receipt](/Volumes/external/music/experiments/accuracy-20261203/package-qa-fixes-2/packages/penthouse-123/rehearsal/score-geometry.json), [rehearsal cues](/Volumes/external/music/experiments/accuracy-20261203/package-qa-fixes-2/packages/penthouse-123/rehearsal/cues.md) and [QA report](/Volumes/external/music/experiments/accuracy-20261203/package-qa-fixes-2/REPORT.md). Method: duration-aware MusicXML screen, saved grid capacity audit; high confidence in counts, no listening, hand-position or independent musical review yet.

## Section-specific MiniFreak auditions (2026-12-05)

- Same retained recording SHA-256 `e8eb1df445e8667b9de0ff03076d4518e8912cd89f5f1cdb9ef14005ed11091d`; prepared audio `/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/penthouse-123/song-agent/recording/20261204T175441377192/bundle/audio.flac` (SHA-256 `acb8e6a36bace794966a91e622b1c7a69a9427a5f7a608397ac06baffeaa2b69`).
- Analyst: Codex local automated evidence; full-song Mega-53 named output separation (model SHA-256 `fdc3451adf207dec813102f3e213c4031870eb2c9939eab6c36d33256ff250b5`); exact prepared clock and raw output hashes checked. Basic Pitch estimated MIDI, not a verified performance.
- Screen: 36/36 fixed six-second named synth windows rejected for low level or same-sample overlap with a non-keyboard model output. This does not establish source absence or purity.
- [Selection and source receipts](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/penthouse-123/screen.json); [Korean audition list](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/penthouse-123/LISTEN-KO.md); [round report](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/REPORT.md).
- Matcher not run due to coordinator wrap-up; no patch is provided. Prepared candidate windows only: 144–150 s (piano); 0–6 s (brass).
- Confidence: low for actual source/patch identity; machine audition candidates only. Reviewer and human listening pending, no hardware import/transfer or existing preset change.
