# Yerin Baek — Dance on You

Recording: 2023 Square concert, public subtitled repost by MsMiaoooo · [source](https://www.bilibili.com/video/BV1ju411T7r7/)

- Source ID: `yerin-baek-dance-on-you-square-2023-BV1ju411T7r7`
- Audio: `/Volumes/external/music/archive/music-copy-lab/runs/yerin-baek-dance-on-you/input.flac`
- Audio SHA-256: `0b4964f01226198c83681683805e867317baaff9f6ebc5245a3f483b039ad01c`
- Retained source interval: 0–173.45 s.

## Existing findings

Imported from the prior instrument map. Confidence below follows that map. See the cited evidence for each claim. Human listening was not verified for this import.

- **Lead vocal** (confirmed). Yerin Baek sings into the microphone in the song footage. [Evidence](https://www.bilibili.com/video/BV1ju411T7r7/)
- **Electric guitar** (confirmed). Electric guitarist plays at one side of the stage opposite the bass player at the keyboard rig. [Evidence](https://www.bilibili.com/video/BV1ju411T7r7/)
- **Electric bass** (confirmed). Close-up shows a bass guitar being plucked at the instrumental break. [Evidence](https://www.bilibili.com/video/BV1ju411T7r7/)
- **Drum kit** (confirmed). The drummer plays behind the kit in the wide stage shots. [Evidence](https://www.bilibili.com/video/BV1ju411T7r7/)
- **Auxiliary percussion** (confirmed). A separate player works the percussion setup with congas and cymbals during the instrumental break. [Evidence](https://www.bilibili.com/video/BV1ju411T7r7/)
- **Keyboard or synth** (probable). A keyboard rig is visible, with the performer playing bass in the inspected angles. Playback and specific keyboard timbres are unresolved. [Evidence](https://www.bilibili.com/video/BV1ju411T7r7/)
- **Possible wind instrument** (unresolved). A saxophone is visible on a stand and the wind player is seated in the inspected view. [Evidence](https://www.bilibili.com/video/BV1ju411T7r7/)
- Approximate visual anchor at 13 s: opening verse.
- Approximate visual anchor at 43 s: first refrain.
- Approximate visual anchor at 93 s: refrain return.
- Approximate visual anchor at 113 s: instrumental break.
- Approximate visual anchor at 142 s: final refrain.

## Prior evidence

- `/Volumes/external/music/archive/music-copy-lab/runs/yerin-baek-dance-on-you/source.json`
- `/Volumes/external/music/archive/music-copy-lab/runs/yerin-baek-dance-on-you/analysis.json`
- `/Volumes/external/music/archive/music-copy-lab/runs/yerin-baek-dance-on-you/instrument-map.json`
- `/Volumes/external/music/archive/music-copy-lab/runs/yerin-baek-dance-on-you/separation-review.json`

## Open questions

- Keyboard/synth contribution
- Wind contribution
- Backing vocal or playback

## Vocal FX measurement candidates (2026-12-03)

- Stem: `/Volumes/external/music/archive/music-copy-lab/runs/yerin-baek-dance-on-you/stems/bs-roformer-sw-fixed-installed/vocals.flac` (SHA-256 `721f2c5a6f78b671481fa9650ed3e54b0da45cf1cfb819085e463839e5e65b72`).
- Matched recording source: `/Volumes/external/music/archive/music-copy-lab/runs/yerin-baek-dance-on-you/input.flac`; source manifest `/Volumes/external/music/archive/music-copy-lab/runs/yerin-baek-dance-on-you/source.json`.
- Analyst: Codex, local 16 kHz stereo measurements and corrected schema-3 calibration (SHA-256 `11f8dc3db08d547f10294314140b879834a5d14d58b25749f67affe01053b44b`). Prior candidates are archived; this revision uses validated AU EQ labels and joint harmony mode/interval evidence.
- These are provisional recreation settings, not identified original FX or replacements for prior rehearsal presets.
- Times below start at the first sample of the retained recording.
- Two 16-second windows selected by highest stem RMS in each half; section labels are not listening-verified.

| Prepared time (s) | Signal measurements | Mantra starting candidate | Evidence |
| --- | --- | --- | --- |
| 64.0–80.0 | Side/mid -12.9 dB; best coherent lag 120 ms (prominence 0.021) | No positive model decision; dry comparison candidate only | [JSON](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/yerin-baek-dance-on-you/square-2023/energy-window-1.json) · [Preset](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/yerin-baek-dance-on-you/square-2023/energy-window-1.xml) |
| 118.0–134.0 | Side/mid -12.4 dB; best coherent lag 105 ms (prominence 0.030) | No positive model decision; dry comparison candidate only | [JSON](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/yerin-baek-dance-on-you/square-2023/energy-window-2.json) · [Preset](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/yerin-baek-dance-on-you/square-2023/energy-window-2.xml) |

- Confidence: low on original-song FX attribution; [corrected controlled-render report](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/REPORT.md) documents separated-domain misses, exact harmony ambiguity and weak correction controls. A lag is not a confirmed echo; no positive decision is not evidence of absence.
- Reviewer: automated exact field read-back through `build_mantra` on the legacy template and all 21 candidate dictionaries on a current 1.2.1 template. Real-song AU playback and human listening remain pending.

## Rehearsal package candidates (2026-12-05)

- Source: `/Volumes/external/music/archive/music-copy-lab/runs/yerin-baek-dance-on-you/input.flac`; SHA-256 `0b4964f01226198c83681683805e867317baaff9f6ebc5245a3f483b039ad01c`.
- Source interval: 0.0–173.4530612244898 s (original-input seconds).
- Analyst: Music Lab tools; Codex evidence review. Method: fresh default live separation, model-assisted band-live arrangement and local tone candidate stages at commit `c72a5764a8c5b6728a95ed444ce169bb2bdc0add`. No paid API or hardware.
- Confidence: uncalibrated machine candidates; reviewer pending; human listening not verified; song agent exit 0.
- Package: [rehearsal](/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/yerin-baek-dance-on-you/rehearsal); [evidence](/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/yerin-baek-dance-on-you/rehearsal/evidence.md).
- Stage results: arrangement=complete; dsp=complete; guitar_fx=complete; guitar_tone=complete; harmony=complete; key=complete; notes=complete; recording=complete; refined_sections=complete; sections=complete; separation=complete; synth_tone=complete; vocal_fx=complete.
- Open questions: source musical boundaries, beat and chord labels, separated instrument presence/bleed, pitch and fingering accuracy, live switching and tone fit. See the package checklist.
- Guitar supplement, same full prepared clock: the default band-live allocation assigned the hybrid player to keys throughout, yielding an empty guitar TAB despite source guitar candidates. Codex reviewed the generated evidence and ran the unchanged `studio/rearrange.py` from the same commit with a copy of the band-live profile fixing the hybrid player to guitar; [alternate band arrangement](/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/yerin-baek-dance-on-you/guitar-only-arrangement) has 751 written TAB notes but leaves 55 modeled guitar phrases player_busy. A distinct source-only review filters the same saved source to its 96 guitar phrases and renders one fixed guitar player: 79 assigned, 15 rests and 2 missing-evidence phrases, 762 written TAB notes over 96 bars. [Guitar source review](/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/yerin-baek-dance-on-you/rehearsal/guitar-source-review); [filtered source and profiles](/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/yerin-baek-dance-on-you/). Evidence review only; no new transcription, no listening, no independent score review. These are alternatives, not additive layers.

## Guitar-priority rehearsal variant (2026-12-05)

- Source and prepared clock: same retained square-2023 recording and 96 measures as the preceding package. Codex reviewed the saved decision ledger and regenerated the complete arrangement using the existing profile format. The dual-role player's keyboard alternate was removed and the guitar pulse role selected. No audio analysis or pitch evidence was changed.
- The original allocation contained 3,575 staff pitches and an empty guitar TAB because the dual-role player received 113 keyboard phrases and no guitar phrases. The new guitar-priority band variant assigns all 79 nonempty native guitar candidates to guitar and writes 762 TAB note fragments. Total assigned ledger rows decrease from 473 to 455; this is a deliberate coverage trade-off.
- [New full-band arrangement cues](/Volumes/external/music/experiments/accuracy-20261203/package-qa-fixes-2/packages/yerin-baek-dance-on-you/arrangement/cues.md) and [allocation receipt](/Volumes/external/music/experiments/accuracy-20261203/package-qa-fixes-2/packages/yerin-baek-dance-on-you/qa-dance.json). The original [machine allocation](/Volumes/external/music/experiments/accuracy-20261203/package-qa-fixes-2/packages/yerin-baek-dance-on-you/machine-allocation/cues.md) now visibly warns that the TAB is empty. Do not combine its scores or guide with the guitar-priority arrangement.
- Method: software evidence review and normal renderer replay, implementation `5611992` plus the other QA corrections; [producer and QA report](/Volumes/external/music/experiments/accuracy-20261203/package-qa-fixes-2/REPORT.md). Confidence is high in ledger and file counts, uncalibrated for source pitch and performance accuracy. Human listening and independent review remain pending.

## Section-specific MiniFreak auditions (2026-12-05)

- Same retained recording SHA-256 `0b4964f01226198c83681683805e867317baaff9f6ebc5245a3f483b039ad01c`; prepared audio `/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/yerin-baek-dance-on-you/song-agent/recording/20261204T182133170653/bundle/audio.flac` (SHA-256 `8775c1a434e6d060e99c0c17d4e7deed7662ba97219d5d14cefcde820515017e`).
- Analyst: Codex local automated evidence; full-song Mega-53 named output separation (model SHA-256 `fdc3451adf207dec813102f3e213c4031870eb2c9939eab6c36d33256ff250b5`); exact prepared clock and raw output hashes checked. Basic Pitch estimated MIDI, not a verified performance.
- Screen: 3/28 fixed six-second named synth windows rejected for low level or same-sample overlap with a non-keyboard model output. This does not establish source absence or purity.
- [Selection and source receipts](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/yerin-baek-dance-on-you/screen.json); [Korean audition list](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/yerin-baek-dance-on-you/LISTEN-KO.md); [round report](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/REPORT.md).
- Default full matcher and the PR69 opt-in adaptive mode use the same estimated phrase and frozen default factory bank; failed/unrun modes retained as unavailable. Machine metrics are distance to estimated audio, not original-patch truth.
- Prepared 60–66 s, Section 6, Mega label synth, -30.7 dBFS (-11.7 dB relative), 37 estimated note spans: full=complete, adaptive=complete. Audition starting point: Planar Picks (Keys, adaptive), spectral transport 0.294 octaves; [new preset copy](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/yerin-baek-dance-on-you/patches/section-01-adaptive.vstpreset).
- Prepared 6–12 s, Intro candidate, Mega label digital-piano, -26.0 dBFS (-2.4 dB relative), 62 estimated note spans: full=complete, adaptive=complete. Audition starting point: FeinerStrings (Strings, full), spectral transport 0.232 octaves; [new preset copy](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/yerin-baek-dance-on-you/patches/section-02-full.vstpreset).
- [Reload and candidate hashes](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/yerin-baek-dance-on-you/evaluation.json).
- Confidence: low for actual source/patch identity; machine audition candidates only. Reviewer and human listening pending, no hardware import/transfer or existing preset change.
