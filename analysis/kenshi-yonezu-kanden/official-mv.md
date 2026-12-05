# Kenshi Yonezu — Kanden

Recording: official-mv · [source](https://www.youtube.com/watch?v=UFQEttrn6CQ)

- Source ID: `kanden-official-mv-UFQEttrn6CQ`
- Audio: `/Volumes/external/music/archive/music-copy-lab/runs/kanden/input.flac`
- Audio SHA-256: `f2c9252c674290144ee3f43652dd0fd0fa8abbef370ee494a9f5fe0a690e1a9f`
- Retained source interval: 0–292.71 s.

## Existing findings

Imported from the prior instrument map. Confidence below follows that map. See the cited evidence for each claim. Human listening was not verified for this import.

- **vocals** (confirmed). Track-specific recording participation; audible regions not reviewed. [Evidence](https://drumsmagazine.jp/news/20200706-yonedukenshi-kanden/)
- **drums** (confirmed). Track-specific recording participation; audible regions not reviewed. [Evidence](https://drumsmagazine.jp/news/20200706-yonedukenshi-kanden/)
- **bass** (confirmed). Track-specific recording participation; audible regions not reviewed. [Evidence](https://drumsmagazine.jp/news/20200706-yonedukenshi-kanden/)
- **guitar** (confirmed). Track-specific recording participation; audible regions not reviewed. [Evidence](https://drumsmagazine.jp/news/20200706-yonedukenshi-kanden/)
- **wind** (confirmed). Track-specific recording participation; audible regions not reviewed. [Evidence](https://drumsmagazine.jp/news/20200706-yonedukenshi-kanden/)
- **strings** (confirmed). Track-specific recording participation; audible regions not reviewed. [Evidence](https://www.fove.tokyo/single-post/straysheep)
- **harp** (confirmed). Track-specific recording participation; audible regions not reviewed. [Evidence](https://www.fove.tokyo/single-post/straysheep)

## Prior evidence

- `/Volumes/external/music/archive/music-copy-lab/runs/kanden-penthouse-fresh-20261020/KANDEN/source.json`
- `/Volumes/external/music/archive/music-copy-lab/runs/kanden-penthouse-fresh-20261020/KANDEN/analysis.json`
- `/Volumes/external/music/archive/music-copy-lab/runs/kanden-penthouse-fresh-20261020/KANDEN/instrument-map.json`
- `/Volumes/external/music/archive/music-copy-lab/runs/kanden/analysis.json`

## Open questions

- Exact audible regions and separation quality not reviewed.
- MV boundaries unverified; full original timeline retained.
- Piano and additional percussion are unconfirmed candidates.

## Vocal FX measurement candidates (2026-12-03)

- Stem: `/Volumes/external/music/archive/music-copy-lab/runs/kanden-penthouse-fresh-20261020/local/KANDEN/bs-roformer-sw-fixed-installed/vocals.flac` (SHA-256 `fb8c1cb7f40477a7dc9a17261ee7ca003d316f0ed84fe59fa18c6d6d9fb0a5f6`).
- Matched recording source: `/Volumes/external/music/archive/music-copy-lab/runs/kanden/input.flac`; source manifest `/Volumes/external/music/archive/music-copy-lab/runs/kanden-penthouse-fresh-20261020/KANDEN/source.json`.
- Analyst: Codex, local 16 kHz stereo measurements and corrected schema-3 calibration (SHA-256 `11f8dc3db08d547f10294314140b879834a5d14d58b25749f67affe01053b44b`). Prior candidates are archived; this revision uses validated AU EQ labels and joint harmony mode/interval evidence.
- These are provisional recreation settings, not identified original FX or replacements for prior rehearsal presets.
- Times below start at the first sample of the retained recording.
- Two 16-second windows selected by highest stem RMS in each half; section labels are not listening-verified.

| Prepared time (s) | Signal measurements | Mantra starting candidate | Evidence |
| --- | --- | --- | --- |
| 72.0–88.0 | Side/mid -11.6 dB; best coherent lag 86 ms (prominence 0.013) | No positive model decision; dry comparison candidate only | [JSON](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/kenshi-yonezu-kanden/official-mv/energy-window-1.json) · [Preset](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/kenshi-yonezu-kanden/official-mv/energy-window-1.xml) |
| 242.0–258.0 | Side/mid -11.3 dB; best coherent lag 74 ms (prominence 0.012) | No positive model decision; dry comparison candidate only | [JSON](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/kenshi-yonezu-kanden/official-mv/energy-window-2.json) · [Preset](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/kenshi-yonezu-kanden/official-mv/energy-window-2.xml) |

- Confidence: low on original-song FX attribution; [corrected controlled-render report](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/REPORT.md) documents separated-domain misses, exact harmony ambiguity and weak correction controls. A lag is not a confirmed echo; no positive decision is not evidence of absence.
- Reviewer: automated exact field read-back through `build_mantra` on the legacy template and all 21 candidate dictionaries on a current 1.2.1 template. Real-song AU playback and human listening remain pending.

## Rehearsal package candidates (2026-12-05)

- Source: `/Volumes/external/music/archive/music-copy-lab/runs/kanden/input.flac`; SHA-256 `f2c9252c674290144ee3f43652dd0fd0fa8abbef370ee494a9f5fe0a690e1a9f`.
- Source interval: 0.0–292.7107709750567 s (original-input seconds).
- Analyst: Music Lab tools; Codex evidence review. Method: fresh default studio separation, model-assisted band-live arrangement and local tone candidate stages at commit `c72a5764a8c5b6728a95ed444ce169bb2bdc0add`. No paid API or hardware.
- Confidence: uncalibrated machine candidates; reviewer pending; human listening not verified; song agent exit 2.
- Package: [rehearsal](/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/kenshi-yonezu-kanden/rehearsal); [evidence](/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/kenshi-yonezu-kanden/rehearsal/evidence.md).
- Stage results: arrangement=complete; dsp=complete; guitar_fx=complete; guitar_tone=complete; harmony=complete; key=complete; notes=complete; recording=complete; refined_sections=complete; sections=complete; separation=complete; synth_tone=unconfirmed; vocal_fx=complete.
- Open questions: source musical boundaries, beat and chord labels, separated instrument presence/bleed, pitch and fingering accuracy, live switching and tone fit. See the package checklist.

## Section-specific MiniFreak auditions (2026-12-05)

- Same retained recording SHA-256 `f2c9252c674290144ee3f43652dd0fd0fa8abbef370ee494a9f5fe0a690e1a9f`; prepared audio `/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/kenshi-yonezu-kanden/song-agent/recording/20261204T162442734640/bundle/audio.flac` (SHA-256 `d5df71f345c43d515b826891a7cfc06d1ca39bb89ae4dfeb9143755db1188898`).
- Analyst: Codex local automated evidence; full-song Mega-53 named output separation (model SHA-256 `fdc3451adf207dec813102f3e213c4031870eb2c9939eab6c36d33256ff250b5`); exact prepared clock and raw output hashes checked. Basic Pitch estimated MIDI, not a verified performance.
- Screen: 44/48 fixed six-second named synth windows rejected for low level or same-sample overlap with a non-keyboard model output. This does not establish source absence or purity.
- [Selection and source receipts](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/kenshi-yonezu-kanden/screen.json); [Korean audition list](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/kenshi-yonezu-kanden/LISTEN-KO.md); [round report](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/REPORT.md).
- Default full matcher and the PR69 opt-in adaptive mode use the same estimated phrase and frozen default factory bank; failed/unrun modes retained as unavailable. Machine metrics are distance to estimated audio, not original-patch truth.
- Prepared 78–84 s, Chorus candidate, Mega label synth, -44.2 dBFS (-28.2 dB relative), 20 estimated note spans: full=complete, adaptive=complete. Audition starting point: Default (Template, adaptive), spectral transport 0.116 octaves; [new preset copy](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/kenshi-yonezu-kanden/patches/section-01-adaptive.vstpreset).
- Prepared 102–108 s, Verse candidate, Mega label piano, -25.5 dBFS (-5.3 dB relative), 27 estimated note spans: full=complete, adaptive=complete. Audition starting point: FeinerStrings (Strings, adaptive), spectral transport 0.291 octaves; [new preset copy](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/kenshi-yonezu-kanden/patches/section-02-adaptive.vstpreset).
- [Reload and candidate hashes](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/kenshi-yonezu-kanden/evaluation.json).
- Confidence: low for actual source/patch identity; machine audition candidates only. Reviewer and human listening pending, no hardware import/transfer or existing preset change.
