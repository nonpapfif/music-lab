# Vaundy — ZERO

Recording: official-mv · [source](https://www.youtube.com/watch?v=Fs7MW0rx9Cw)

- Source ID: `vaundy-zero-official-mv-Fs7MW0rx9Cw`
- Audio: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/vaundy-zero/source/input.flac`
- Audio SHA-256: `9124c8aa5c148d68e7a8dfb4161dd3e4fcf15c443696d8f9e8353cca4517301b`
- Retained source interval: 0–236.59 s.

## Existing findings

Imported from the prior instrument map. Confidence below follows that map. See the cited evidence for each claim. Human listening was not verified for this import.

- **Vocals** (confirmed). Track-specific credit transcription lists Vaundy on vocals, BOBO on drums, Ichiro Yoshida on bass and TAIKING on guitar. [Evidence](https://musicbrainz.org/release/c359d4d5-ce96-46f5-b684-0110101c3d29/disc/1)
- **Drums** (confirmed). Track-specific credit transcription lists Vaundy on vocals, BOBO on drums, Ichiro Yoshida on bass and TAIKING on guitar. [Evidence](https://musicbrainz.org/release/c359d4d5-ce96-46f5-b684-0110101c3d29/disc/1)
- **Bass** (confirmed). Track-specific credit transcription lists Vaundy on vocals, BOBO on drums, Ichiro Yoshida on bass and TAIKING on guitar. [Evidence](https://musicbrainz.org/release/c359d4d5-ce96-46f5-b684-0110101c3d29/disc/1)
- **Guitars** (confirmed). Track-specific credit transcription lists Vaundy on vocals, BOBO on drums, Ichiro Yoshida on bass and TAIKING on guitar. [Evidence](https://musicbrainz.org/release/c359d4d5-ce96-46f5-b684-0110101c3d29/disc/1)

## Prior evidence

- `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/vaundy-zero/source.json`
- `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/vaundy-zero/analysis.json`
- `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/vaundy-zero/instrument-map.json`
- `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/vaundy-zero/separation-review.json`

## Open questions

- Guitar role and overdub count
- Any keyboard, synth, or additional parts

## Rehearsal tones

The prior Mantra set has 4 section presets under `~/Music/mantra-rehearsal-6songs-20261128/01-vaundy-zero`. Its cue sheet is the Markdown file at the root of `~/Music/mantra-rehearsal-6songs-20261128`. These settings are rehearsal choices.

## Vocal FX measurement candidates (2026-12-03)

- Stem: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/vaundy-zero/local/bs-roformer-sw-fixed-installed/vocals.flac` (SHA-256 `1a20c780cda73b21a777629c03ffd44d1531ea05d4b4ed39e014020a716bd005`).
- Matched recording source: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/vaundy-zero/source/input.flac`; source manifest `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/vaundy-zero/source.json`.
- Analyst: Codex, local 16 kHz stereo measurements and corrected schema-3 calibration (SHA-256 `11f8dc3db08d547f10294314140b879834a5d14d58b25749f67affe01053b44b`). Prior candidates are archived; this revision uses validated AU EQ labels and joint harmony mode/interval evidence.
- These are provisional recreation settings, not identified original FX or replacements for prior rehearsal presets.
- Times below start at the first sample of the retained recording.
- Two 16-second windows selected by highest stem RMS in each half; section labels are not listening-verified.

| Prepared time (s) | Signal measurements | Mantra starting candidate | Evidence |
| --- | --- | --- | --- |
| 56.0–72.0 | Side/mid -8.7 dB; best coherent lag 74 ms (prominence 0.015); strongest side/lead interval +12 semitones (frame fraction 0.21) | No positive model decision; dry comparison candidate only | [JSON](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/vaundy-zero/official-mv/energy-window-1.json) · [Preset](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/vaundy-zero/official-mv/energy-window-1.xml) |
| 150.0–166.0 | Side/mid -15.0 dB; best coherent lag 66 ms (prominence 0.012) | No positive model decision; dry comparison candidate only | [JSON](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/vaundy-zero/official-mv/energy-window-2.json) · [Preset](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/vaundy-zero/official-mv/energy-window-2.xml) |

- Confidence: low on original-song FX attribution; [corrected controlled-render report](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/REPORT.md) documents separated-domain misses, exact harmony ambiguity and weak correction controls. A lag is not a confirmed echo; no positive decision is not evidence of absence.
- Reviewer: automated exact field read-back through `build_mantra` on the legacy template and all 21 candidate dictionaries on a current 1.2.1 template. Real-song AU playback and human listening remain pending.
