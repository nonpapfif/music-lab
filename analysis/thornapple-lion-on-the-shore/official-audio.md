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

## Key evidence — 2026-12-03

- Source: the hash-verified original recording above, `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/thornapple-lion-on-the-shore/source/input.flac`; retained-audio interval 0–340.25 s. The computed source SHA-256 matches the note.
- Analyst: Codex, local spectral measurement and a frozen 24-key conditional ranker. Training and selection used public GTZAN/GuitarSet key annotations, not this song. The method pools tuning-adjusted chroma, low-register chroma, and triad votes. It uses no paid API or new stem separation.
- Global key candidate: **C minor**. Whole-mix ranks (uncalibrated ranking scores, not probabilities): C minor 5.203, G minor 3.932, F minor 3.023. Replacing the low-register chroma with the existing bass stem still selects C minor. Previous Studio note-duration candidate: unclassified.
- Local and stem evidence: C minor appears in 16 of 29 windows and G minor in 7. The vocal, guitar, and bass stems separately choose C minor; the bass stem pitch-class weights are C 0.24, G 0.22, F 0.10, Eb 0.09. The 12–48 s, 120–144 s and 288–312 s regions rank G minor, and 228–276 s contains other major/minor candidates. These fixed windows are not verified musical boundaries. This supports C minor as a global working key without asserting that the whole performance stays there.
- Existing estimated stems inspected read-only: vocals: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/thornapple-lion-on-the-shore/local/bs-roformer-sw-fixed-installed/vocals.flac` (SHA-256 `4e3baf648f5a475ed12799ac9dbbfd613a1fda3555b4aaa8bc41840af794dbc9`); guitar: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/thornapple-lion-on-the-shore/local/bs-roformer-sw-fixed-installed/guitar.flac` (SHA-256 `8190192e9f6eb798cd3e88acb53f4b1600b554f10a124684ea7db1f0e4961685`); bass: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/thornapple-lion-on-the-shore/local/bs-roformer-sw-fixed-installed/bass.flac` (SHA-256 `3f4358945b2424f33f812b998d98bc1a3d65482193668ca2e7b6ff967f6b7679`).
- Evidence JSON: `/Volumes/external/music/experiments/accuracy-20261203/tempo-key/key-only/songs/thornapple-lion-on-the-shore.json`. Public benchmark: `/Volumes/external/music/experiments/accuracy-20261203/tempo-key/REPORT.md`.
- Confidence: moderate for the global key; local key changes are uncertain. **Reviewer: user pending.** No human listening or direct verification of local modulation boundaries was performed; these are model candidates, not confirmed key signatures.
