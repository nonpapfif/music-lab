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

## Key evidence — 2026-12-03

- Source: the hash-verified original recording above, `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/vaundy-zero/source/input.flac`; retained-audio interval 0–236.59 s. The computed source SHA-256 matches the note.
- Analyst: Codex, local spectral measurement and a frozen 24-key conditional ranker. Training and selection used public GTZAN/GuitarSet key annotations, not this song. The method pools tuning-adjusted chroma, low-register chroma, and triad votes. It uses no paid API or new stem separation.
- Global key candidate: **A minor**. Whole-mix ranks (uncalibrated ranking scores, not probabilities): A minor 6.087, D minor 3.582, E minor 3.037. Replacing the low-register chroma with the existing bass stem still selects A minor. Previous Studio note-duration candidate: unclassified.
- Local and stem evidence: A minor appears in 16 of 20 consecutive non-overlapping 12-second windows. Vocal, guitar, and bass stem rankings separately choose A minor. The bass stem pitch-class weights are A 0.340, G 0.202, D 0.128 and E 0.104. The mix triad votes include both A major and A minor, so modal mixture is plausible. The prior D-major rehearsal report (`/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/quad-cortex-presets-miyavi-tele.md`; prior analyst unknown) is not supported as a whole-recording key by this pass; the 216–228 s window ranks D major.
- Existing estimated stems inspected read-only: vocals: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/vaundy-zero/local/bs-roformer-sw-fixed-installed/vocals.flac` (SHA-256 `1a20c780cda73b21a777629c03ffd44d1531ea05d4b4ed39e014020a716bd005`); guitar: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/vaundy-zero/local/bs-roformer-sw-fixed-installed/guitar.flac` (SHA-256 `0e0354071fdd965b3876bceed3e37cee061ccaefb5231fe9a472c2ae10a99145`); bass: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/vaundy-zero/local/bs-roformer-sw-fixed-installed/bass.flac` (SHA-256 `b370fb89fdc6bcd6a01a8f7f7017265f5951fe0aa01b871e7d268b3a5748909d`).
- Evidence JSON: `/Volumes/external/music/experiments/accuracy-20261203/tempo-key/key-only/songs/vaundy-zero.json`. Public benchmark: `/Volumes/external/music/experiments/accuracy-20261203/tempo-key/REPORT.md`.
- Confidence: high for the whole-recording model hypothesis. **Reviewer: user pending.** No human listening or direct verification of local modulation boundaries was performed; these are model candidates, not confirmed key signatures.
