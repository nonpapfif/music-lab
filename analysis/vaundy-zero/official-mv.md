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

## Guitar effects measurement candidates (2026-12-03)

- Existing BS Roformer SW Fixed guitar estimate: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/vaundy-zero/local/bs-roformer-sw-fixed-installed/guitar.flac`
- Stem SHA-256: `0e0354071fdd965b3876bceed3e37cee061ccaefb5231fe9a472c2ae10a99145`; analyzed 24/24 fixed windows; last classified window ends at 236.59 s. Quiet windows were not classified.
- Method: Codex guitar-fx worker, signal features and controlled-render-tuned classifier. Calibration uses human GuitarSet pickup recordings with known effects, not this recording's rig.
- Model SHA-256: `d8e08776215c3bd514cff7e19245c435a13aaa99dd956fb0ba75451bde519eae`
- Gain candidates across analyzed windows: crunch: 13/24, high: 9/24, edge: 2/24. These are model classifications, not confirmed gain levels.
- Window-level effect estimates, measurements and QC starting values: `/Volumes/external/music/experiments/accuracy-20261203/guitar-fx/songs/vaundy-zero.json`
- Confidence: low for exact original effects or settings. Transfer to Archetype AUs was weaker than fixed rules, and separation reduced controlled-render accuracy. The archived separation review is not listening-verified.
- Reviewer: pending the user's ear; no human listening or QC hardware validation was performed. No preset was applied.
