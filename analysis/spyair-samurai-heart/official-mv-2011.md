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

## Key evidence — 2026-12-03

- Source: the hash-verified original recording above, `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/samurai-heart/source/input.flac`; retained-audio interval 0–214.71 s. The computed source SHA-256 matches the note.
- Analyst: Codex, local spectral measurement and a frozen 24-key conditional ranker. Training and selection used public GTZAN/GuitarSet key annotations, not this song. The method pools tuning-adjusted chroma, low-register chroma, and triad votes. It uses no paid API or new stem separation.
- Global key candidate: **Eb major (D# major in model spelling)**. Whole-mix ranks (uncalibrated ranking scores, not probabilities): D# major 5.837, C minor 3.921, A# major 3.890. Replacing the low-register chroma with the existing bass stem still selects D# major. Previous Studio note-duration candidate: unclassified.
- Local and stem evidence: Eb major appears in 12 of 18 windows. The guitar stem chooses Eb major, the vocal stem chooses Bb major, and the bass stem chooses Ab major (enharmonic spellings in the JSON). Mix triad votes include Eb major 0.44, C minor 0.16, G minor 0.12, and Bb major 0.11. The 12–24 s window ranks C minor; other local alternatives need ear review. Eb is the conventional enharmonic spelling for this major key.
- Existing estimated stems inspected read-only: vocals: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/samurai-heart/local/bs-roformer-sw-fixed-installed/vocals.flac` (SHA-256 `e23f726b9d67ab2105f5434658b3e81520f38dded4f33abe2deda364595f7ca8`); guitar: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/samurai-heart/local/bs-roformer-sw-fixed-installed/guitar.flac` (SHA-256 `8602fe4462d3ee582f23bf07e4ce35c1daffd89676b595378b9c6b2e4dc596c6`); bass: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/samurai-heart/local/bs-roformer-sw-fixed-installed/bass.flac` (SHA-256 `c8218baba0e71da0963e44989f3fa66c73e84828505628417df364beeda31657`).
- Evidence JSON: `/Volumes/external/music/experiments/accuracy-20261203/tempo-key/key-only/songs/spyair-samurai-heart.json`. Public benchmark: `/Volumes/external/music/experiments/accuracy-20261203/tempo-key/REPORT.md`.
- Confidence: moderately high for the global hypothesis. **Reviewer: user pending.** No human listening or direct verification of local modulation boundaries was performed; these are model candidates, not confirmed key signatures.
