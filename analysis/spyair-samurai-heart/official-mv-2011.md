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

## Guitar effects measurement candidates (2026-12-03)

- Existing BS Roformer SW Fixed guitar estimate: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/samurai-heart/local/bs-roformer-sw-fixed-installed/guitar.flac`
- Stem SHA-256: `8602fe4462d3ee582f23bf07e4ce35c1daffd89676b595378b9c6b2e4dc596c6`; analyzed 19/22 fixed windows; last classified window ends at 200.00 s. Quiet windows were not classified.
- Method: Codex guitar-fx worker, signal features and controlled-render-tuned classifier. Calibration uses human GuitarSet pickup recordings with known effects, not this recording's rig.
- Model SHA-256: `d8e08776215c3bd514cff7e19245c435a13aaa99dd956fb0ba75451bde519eae`
- Gain candidates across analyzed windows: crunch: 16/19, edge: 3/19. These are model classifications, not confirmed gain levels.
- Window-level effect estimates, measurements and QC starting values: `/Volumes/external/music/experiments/accuracy-20261203/guitar-fx/songs/samurai-heart.json`
- Confidence: low for exact original effects or settings. Transfer to Archetype AUs was weaker than fixed rules, and separation reduced controlled-render accuracy. The archived separation review is not listening-verified.
- Reviewer: pending the user's ear; no human listening or QC hardware validation was performed. No preset was applied.
