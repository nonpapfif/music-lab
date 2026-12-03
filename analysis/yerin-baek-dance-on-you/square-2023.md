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
- Analyst: Codex, local 16 kHz stereo signal measurements and frozen VocalSet-calibrated Mantra/Pedalboard estimator (SHA-256 `a8789534612c6242c4e1f973cceaf976478cb934922d53b0d10ec46afbcb5da1`).
- These are provisional recreation settings, not identified original FX or a replacement for prior rehearsal presets.
- Times below start at the first sample of the retained recording.
- Two 16-second windows were selected by highest stem RMS in each half; section labels are not listening-verified.

| Prepared time (s) | Signal measurements | Mantra starting candidate | Evidence |
| --- | --- | --- | --- |
| 64.0–80.0 | Side/mid -12.9 dB; best coherent lag 120 ms (prominence 0.021) | Hall mix 0.48731, decay 0.55353, pre 35.654 ms (pre-delay prior) | [JSON](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/songs/yerin-baek-dance-on-you/square-2023/energy-window-1.json) · [Preset](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/songs/yerin-baek-dance-on-you/square-2023/energy-window-1.xml) |
| 118.0–134.0 | Side/mid -12.4 dB; best coherent lag 105 ms (prominence 0.030) | Hall mix 0.47449, decay 0.59264, pre 35.654 ms (pre-delay prior) | [JSON](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/songs/yerin-baek-dance-on-you/square-2023/energy-window-2.json) · [Preset](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/songs/yerin-baek-dance-on-you/square-2023/energy-window-2.xml) |

- Confidence: low on original-song FX attribution. The held-out separated-render benchmark reached macro-F1 0.495; correction effects and exact harmony mode/interval remain weak. A lag is not a confirmed echo, and no positive decision is not proof of absence.
- Reviewer: automated exact field read-back through `build_mantra`; original source and installed preset were unchanged. No real-song listening or AU playback of these candidate files was performed. Human and independent review are pending.
