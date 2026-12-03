# Sakanaction — Wasurerarenaino

Recording: official-mv · [source](https://www.youtube.com/watch?v=BxqYUbNR-c0)

- Source ID: `sakanaction-wasurerarenaino-official-mv-BxqYUbNR-c0`
- Audio: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/sakanaction-wasurerarenaino/source/input.flac`
- Audio SHA-256: `2d2ded05dd3c1644d4857d6f8d4346076fab2e6813efce44b4ebea0a0067fdc7`
- Retained source interval: 0–248.69 s.

## Existing findings

Imported from the prior instrument map. Confidence below follows that map. See the cited evidence for each claim. Human listening was not verified for this import.

- **Vocals** (confirmed). Published analysis of the chorus identifies drums, bass, guitar and synth. The artist's official MV identifies the sung performance. The archived analysis records short electronic keyboard-like attacks and a sustained upper texture. [Evidence](https://abc-musicschool.com/dtm_blog/3947/)
- **Drums** (confirmed). Published analysis of the chorus identifies drums, bass, guitar and synth. The artist's official MV identifies the sung performance. The archived analysis records short electronic keyboard-like attacks and a sustained upper texture. [Evidence](https://abc-musicschool.com/dtm_blog/3947/)
- **Bass** (confirmed). Published analysis of the chorus identifies drums, bass, guitar and synth. The artist's official MV identifies the sung performance. The archived analysis records short electronic keyboard-like attacks and a sustained upper texture. [Evidence](https://abc-musicschool.com/dtm_blog/3947/)
- **Guitars** (confirmed). Published analysis of the chorus identifies drums, bass, guitar and synth. The artist's official MV identifies the sung performance. The archived analysis records short electronic keyboard-like attacks and a sustained upper texture. [Evidence](https://abc-musicschool.com/dtm_blog/3947/)
- **Synth and electronic keyboard** (confirmed). Published analysis of the chorus identifies drums, bass, guitar and synth. The artist's official MV identifies the sung performance. The archived analysis records short electronic keyboard-like attacks and a sustained upper texture. [Evidence](https://abc-musicschool.com/dtm_blog/3947/)
- **Bell-like pitched attack with a short decaying body** (probable) · 13.73–25 s, 103–114 s. Model describes bell-like or metallic plucked notes in the mix and separation.
- **Repeated low-register line** (probable) · 81–93 s, 153–160 s. Below 160 Hz, the synth and bass estimates have correlations of 0.997 and 0.994 at 81–85 s and 88–92 s.
- **Soft sustained upper texture** (probable) · 81–93 s, 155–167 s. Describes a soft pad-like upper layer in the separated excerpts.

## Prior evidence

- `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/sakanaction-wasurerarenaino/source.json`
- `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/sakanaction-wasurerarenaino/analysis.json`
- `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/sakanaction-wasurerarenaino/instrument-map.json`
- `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/sakanaction-wasurerarenaino/separation-review.json`

## Open questions

- Identity of the bridge upper texture
- Whether chorus and intro electronic parts use the same patch

## Rehearsal tones

The prior Mantra set has 4 section presets under `~/Music/mantra-rehearsal-6songs-20261128/02-sakanaction-wasurerarenaino`. Its cue sheet is the Markdown file at the root of `~/Music/mantra-rehearsal-6songs-20261128`. These settings are rehearsal choices.

## Vocal FX measurement candidates (2026-12-03)

- Stem: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/sakanaction-wasurerarenaino/local/bs-roformer-sw-fixed-installed/vocals.flac` (SHA-256 `935282ff90b233f0ab71b626e320217bdc4464a25112ffa762c3a1e3f30a5cc0`).
- Matched recording source: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/sakanaction-wasurerarenaino/source/input.flac`; source manifest `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/sakanaction-wasurerarenaino/source.json`.
- Analyst: Codex, local 16 kHz stereo measurements and corrected schema-3 calibration (SHA-256 `11f8dc3db08d547f10294314140b879834a5d14d58b25749f67affe01053b44b`). Prior candidates are archived; this revision uses validated AU EQ labels and joint harmony mode/interval evidence.
- These are provisional recreation settings, not identified original FX or replacements for prior rehearsal presets.
- Times below start at the first sample of the retained recording.
- Two 16-second windows selected by highest stem RMS in each half; section labels are not listening-verified.

| Prepared time (s) | Signal measurements | Mantra starting candidate | Evidence |
| --- | --- | --- | --- |
| 64.0–80.0 | Side/mid -19.4 dB; best coherent lag 73 ms (prominence 0.027) | Hall mix 0.35692, decay 0.53636, pre 35.654 ms | [JSON](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/sakanaction-wasurerarenaino/official-mv/energy-window-1.json) · [Preset](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/sakanaction-wasurerarenaino/official-mv/energy-window-1.xml) |
| 180.0–196.0 | Side/mid -16.1 dB; best coherent lag 68 ms (prominence 0.050) | No positive model decision; dry comparison candidate only | [JSON](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/sakanaction-wasurerarenaino/official-mv/energy-window-2.json) · [Preset](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/sakanaction-wasurerarenaino/official-mv/energy-window-2.xml) |

- Confidence: low on original-song FX attribution; [corrected controlled-render report](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/REPORT.md) documents separated-domain misses, exact harmony ambiguity and weak correction controls. A lag is not a confirmed echo; no positive decision is not evidence of absence.
- Reviewer: automated exact field read-back through `build_mantra` on the legacy template and all 21 candidate dictionaries on a current 1.2.1 template. Real-song AU playback and human listening remain pending.
