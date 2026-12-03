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
- Analyst: Codex, local 16 kHz stereo signal measurements and frozen VocalSet-calibrated Mantra/Pedalboard estimator (SHA-256 `a8789534612c6242c4e1f973cceaf976478cb934922d53b0d10ec46afbcb5da1`).
- These are provisional recreation settings, not identified original FX or a replacement for prior rehearsal presets.
- Times below start at the first sample of the retained recording.
- Two 16-second windows were selected by highest stem RMS in each half; section labels are not listening-verified.

| Prepared time (s) | Signal measurements | Mantra starting candidate | Evidence |
| --- | --- | --- | --- |
| 32.0–48.0 | Side/mid -10.4 dB; best coherent lag 118 ms (prominence 0.010) | No positive model decision; dry comparison candidate only | [JSON](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/songs/penthouse-123/official-mv/energy-window-1.json) · [Preset](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/songs/penthouse-123/official-mv/energy-window-1.xml) |
| 124.0–140.0 | Side/mid -6.1 dB; best coherent lag 244 ms (prominence 0.018) | Hall mix 0.41781, decay 0.59612, pre 35.654 ms (pre-delay prior); Doubler spread 64.034%, level -5.6153 dB | [JSON](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/songs/penthouse-123/official-mv/energy-window-2.json) · [Preset](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/songs/penthouse-123/official-mv/energy-window-2.xml) |

- Confidence: low on original-song FX attribution. The held-out separated-render benchmark reached macro-F1 0.495; correction effects and exact harmony mode/interval remain weak. A lag is not a confirmed echo, and no positive decision is not proof of absence.
- Reviewer: automated exact field read-back through `build_mantra`; original source and installed preset were unchanged. No real-song listening or AU playback of these candidate files was performed. Human and independent review are pending.
