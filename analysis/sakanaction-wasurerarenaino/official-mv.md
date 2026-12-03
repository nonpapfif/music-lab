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

## Guitar effects measurement candidates (2026-12-03)

- Existing BS Roformer SW Fixed guitar estimate: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/sakanaction-wasurerarenaino/local/bs-roformer-sw-fixed-installed/guitar.flac`
- Stem SHA-256: `a3f8121f4b2085d6efff65f5c4f3419bce1914c582f5e6780d562a11beb0afb3`; analyzed 23/25 fixed windows; last classified window ends at 248.69 s. Quiet windows were not classified.
- Method: Codex guitar-fx worker, signal features and controlled-render-tuned classifier. Calibration uses human GuitarSet pickup recordings with known effects, not this recording's rig.
- Model SHA-256: `d8e08776215c3bd514cff7e19245c435a13aaa99dd956fb0ba75451bde519eae`
- Gain candidates across analyzed windows: crunch: 16/23, edge: 4/23, clean: 3/23. These are model classifications, not confirmed gain levels.
- Window-level effect estimates, measurements and QC starting values: `/Volumes/external/music/experiments/accuracy-20261203/guitar-fx/songs/sakanaction-wasurerarenaino.json`
- Confidence: low for exact original effects or settings. Transfer to Archetype AUs was weaker than fixed rules, and separation reduced controlled-render accuracy. The archived separation review is not listening-verified.
- Reviewer: pending the user's ear; no human listening or QC hardware validation was performed. No preset was applied.
