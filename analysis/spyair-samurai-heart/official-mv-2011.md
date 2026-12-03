# SPYAIR — Samurai Heart (Some Like It Hot!!)

Recording: 2011-original-official-mv · [source](https://www.youtube.com/watch?v=KpM6xNAgRoI)

- Source ID: `samurai-heart-2011-original-official-mv-KpM6xNAgRoI`
- Audio: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/samurai-heart/source/input.flac`
- Audio SHA-256: `0c36c2c0ff1d20dc0c1dae26ca0df6e5d445be4fa112d4f72b9f0b70dd1ae92f`
- Retained source interval: 0–214.71 s.

## Existing findings

Imported from the prior instrument map. Confidence below follows that map. See the cited evidence for each claim. Human listening was not verified for this import.

- **Vocals** (confirmed). Contemporaneous release interview names the original vocal, drum, bass, and guitar roles and discusses this song's live groove and guitar solo. [Evidence](https://music.fanplus.co.jp/special/20110600827fa3a3c)
- **Drums** (confirmed). Contemporaneous release interview names the original vocal, drum, bass, and guitar roles and discusses this song's live groove and guitar solo. [Evidence](https://music.fanplus.co.jp/special/20110600827fa3a3c)
- **Bass** (confirmed). Contemporaneous release interview names the original vocal, drum, bass, and guitar roles and discusses this song's live groove and guitar solo. [Evidence](https://music.fanplus.co.jp/special/20110600827fa3a3c)
- **Guitars** (confirmed). Contemporaneous release interview names the original vocal, drum, bass, and guitar roles and discusses this song's live groove and guitar solo. [Evidence](https://music.fanplus.co.jp/special/20110600827fa3a3c)

## Prior evidence

- `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/samurai-heart/source.json`
- `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/samurai-heart/analysis.json`
- `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/samurai-heart/instrument-map.json`
- `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/samurai-heart/separation-review.json`

## Open questions

- Separate backing-vocal overdubs
- Which DJ or programmed sounds form independent layers

## Rehearsal tones

The prior Mantra set has 5 section presets under `~/Music/mantra-rehearsal-6songs-20261128/03-spyair-samurai-heart`. Its cue sheet is the Markdown file at the root of `~/Music/mantra-rehearsal-6songs-20261128`. These settings are rehearsal choices.

## Vocal FX measurement candidates (2026-12-03)

- Stem: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/samurai-heart/local/bs-roformer-sw-fixed-installed/vocals.flac` (SHA-256 `e23f726b9d67ab2105f5434658b3e81520f38dded4f33abe2deda364595f7ca8`).
- Matched recording source: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/samurai-heart/source/input.flac`; source manifest `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/samurai-heart/source.json`.
- Analyst: Codex, local 16 kHz stereo signal measurements and frozen VocalSet-calibrated Mantra/Pedalboard estimator (SHA-256 `a8789534612c6242c4e1f973cceaf976478cb934922d53b0d10ec46afbcb5da1`).
- These are provisional recreation settings, not identified original FX or a replacement for prior rehearsal presets.
- Times below start at the first sample of the retained recording.
- Two 16-second windows were selected by highest stem RMS in each half; section labels are not listening-verified.

| Prepared time (s) | Signal measurements | Mantra starting candidate | Evidence |
| --- | --- | --- | --- |
| 56.0–72.0 | Side/mid -11.9 dB; best coherent lag 77 ms (prominence 0.009) | No positive model decision; dry comparison candidate only | [JSON](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/songs/spyair-samurai-heart/official-mv-2011/energy-window-1.json) · [Preset](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/songs/spyair-samurai-heart/official-mv-2011/energy-window-1.xml) |
| 107.0–123.0 | Side/mid -10.6 dB; best coherent lag 83 ms (prominence 0.011); strongest side/lead interval -3 semitones (frame fraction 0.34) | Harmony 4 chromatic semitones | [JSON](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/songs/spyair-samurai-heart/official-mv-2011/energy-window-2.json) · [Preset](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/songs/spyair-samurai-heart/official-mv-2011/energy-window-2.xml) |

- Confidence: low on original-song FX attribution. The held-out separated-render benchmark reached macro-F1 0.495; correction effects and exact harmony mode/interval remain weak. A lag is not a confirmed echo, and no positive decision is not proof of absence.
- Reviewer: automated exact field read-back through `build_mantra`; original source and installed preset were unchanged. No real-song listening or AU playback of these candidate files was performed. Human and independent review are pending.
