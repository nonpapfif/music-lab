# Thornapple — Lion on the Shore

Recording: official-audio · [source](https://www.youtube.com/watch?v=n0TLYrEDka8)

- Source ID: `thornapple-lion-on-the-shore-official-audio-n0TLYrEDka8`
- Audio: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/thornapple-lion-on-the-shore/source/input.flac`
- Audio SHA-256: `8597aa33c5bbab01ee5930b8ad5143345d771a19a4d8730e4afd078e83c63199`
- Retained source interval: 0–340.25 s.

## Existing findings

Imported from the prior instrument map. Confidence below follows that map. See the cited evidence for each claim. Human listening was not verified for this import.

- **Vocals** (confirmed). Track-specific published transcriptions identify guitar, bass and drums. The artist's official studio release identifies the sung track and provides the lyrics. [Evidence](https://www.akbobada.com/musicDetail.html?musicID=65588)
- **Drums** (confirmed). Track-specific published transcriptions identify guitar, bass and drums. The artist's official studio release identifies the sung track and provides the lyrics. [Evidence](https://www.akbobada.com/musicDetail.html?musicID=65588)
- **Bass** (confirmed). Track-specific published transcriptions identify guitar, bass and drums. The artist's official studio release identifies the sung track and provides the lyrics. [Evidence](https://www.akbobada.com/musicDetail.html?musicID=65588)
- **Guitars** (confirmed). Track-specific published transcriptions identify guitar, bass and drums. The artist's official studio release identifies the sung track and provides the lyrics. [Evidence](https://www.akbobada.com/musicDetail.html?musicID=65588)

## Prior evidence

- `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/thornapple-lion-on-the-shore/source.json`
- `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/thornapple-lion-on-the-shore/analysis.json`
- `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/thornapple-lion-on-the-shore/instrument-map.json`
- `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/thornapple-lion-on-the-shore/separation-review.json`

## Open questions

- Guitar overdub count and roles
- Any separate keyboard or synth layer

## Rehearsal tones

The prior Mantra set has 4 section presets under `~/Music/mantra-rehearsal-6songs-20261128/04-thornapple-lion`. Its cue sheet is the Markdown file at the root of `~/Music/mantra-rehearsal-6songs-20261128`. These settings are rehearsal choices.

## Vocal FX measurement candidates (2026-12-03)

- Stem: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/thornapple-lion-on-the-shore/local/bs-roformer-sw-fixed-installed/vocals.flac` (SHA-256 `4e3baf648f5a475ed12799ac9dbbfd613a1fda3555b4aaa8bc41840af794dbc9`).
- Matched recording source: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/thornapple-lion-on-the-shore/source/input.flac`; source manifest `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/thornapple-lion-on-the-shore/source.json`.
- Analyst: Codex, local 16 kHz stereo signal measurements and frozen VocalSet-calibrated Mantra/Pedalboard estimator (SHA-256 `a8789534612c6242c4e1f973cceaf976478cb934922d53b0d10ec46afbcb5da1`).
- These are provisional recreation settings, not identified original FX or a replacement for prior rehearsal presets.
- Times below start at the first sample of the retained recording.
- Two 16-second windows were selected by highest stem RMS in each half; section labels are not listening-verified.

| Prepared time (s) | Signal measurements | Mantra starting candidate | Evidence |
| --- | --- | --- | --- |
| 96.0–112.0 | Side/mid -21.6 dB; best coherent lag 149 ms (prominence 0.025) | Hall mix 0.3925, decay 0.55336, pre 35.654 ms (pre-delay prior) | [JSON](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/songs/thornapple-lion-on-the-shore/official-audio/energy-window-1.json) · [Preset](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/songs/thornapple-lion-on-the-shore/official-audio/energy-window-1.xml) |
| 274.0–290.0 | Side/mid -22.2 dB; best coherent lag 82 ms (prominence 0.047) | No positive model decision; dry comparison candidate only | [JSON](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/songs/thornapple-lion-on-the-shore/official-audio/energy-window-2.json) · [Preset](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/songs/thornapple-lion-on-the-shore/official-audio/energy-window-2.xml) |

- Confidence: low on original-song FX attribution. The held-out separated-render benchmark reached macro-F1 0.495; correction effects and exact harmony mode/interval remain weak. A lag is not a confirmed echo, and no positive decision is not proof of absence.
- Reviewer: automated exact field read-back through `build_mantra`; original source and installed preset were unchanged. No real-song listening or AU playback of these candidate files was performed. Human and independent review are pending.
