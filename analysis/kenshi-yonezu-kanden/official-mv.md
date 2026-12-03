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
- Analyst: Codex, local 16 kHz stereo signal measurements and frozen VocalSet-calibrated Mantra/Pedalboard estimator (SHA-256 `a8789534612c6242c4e1f973cceaf976478cb934922d53b0d10ec46afbcb5da1`).
- These are provisional recreation settings, not identified original FX or a replacement for prior rehearsal presets.
- Times below start at the first sample of the retained recording.
- Two 16-second windows were selected by highest stem RMS in each half; section labels are not listening-verified.

| Prepared time (s) | Signal measurements | Mantra starting candidate | Evidence |
| --- | --- | --- | --- |
| 72.0–88.0 | Side/mid -11.6 dB; best coherent lag 86 ms (prominence 0.013) | No positive model decision; dry comparison candidate only | [JSON](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/songs/kenshi-yonezu-kanden/official-mv/energy-window-1.json) · [Preset](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/songs/kenshi-yonezu-kanden/official-mv/energy-window-1.xml) |
| 242.0–258.0 | Side/mid -11.3 dB; best coherent lag 74 ms (prominence 0.012) | No positive model decision; dry comparison candidate only | [JSON](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/songs/kenshi-yonezu-kanden/official-mv/energy-window-2.json) · [Preset](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/songs/kenshi-yonezu-kanden/official-mv/energy-window-2.xml) |

- Confidence: low on original-song FX attribution. The held-out separated-render benchmark reached macro-F1 0.495; correction effects and exact harmony mode/interval remain weak. A lag is not a confirmed echo, and no positive decision is not proof of absence.
- Reviewer: automated exact field read-back through `build_mantra`; original source and installed preset were unchanged. No real-song listening or AU playback of these candidate files was performed. Human and independent review are pending.
