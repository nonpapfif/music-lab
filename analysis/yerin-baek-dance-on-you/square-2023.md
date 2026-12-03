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
