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

## Guitar effects measurement candidates (2026-12-03)

- Existing BS Roformer SW Fixed guitar estimate: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/vaundy-zero/local/bs-roformer-sw-fixed-installed/guitar.flac`
- Stem SHA-256: `0e0354071fdd965b3876bceed3e37cee061ccaefb5231fe9a472c2ae10a99145`; analyzed 24/24 fixed windows; last classified window ends at 236.59 s. Quiet windows were not classified.
- Method: Codex guitar-fx worker, signal features and controlled-render-tuned classifier. Calibration uses human GuitarSet pickup recordings with known effects, not this recording's rig.
- Model SHA-256: `d8e08776215c3bd514cff7e19245c435a13aaa99dd956fb0ba75451bde519eae`
- Gain candidates across analyzed windows: crunch: 13/24, high: 9/24, edge: 2/24. These are model classifications, not confirmed gain levels.
- Window-level effect estimates, measurements and QC starting values: `/Volumes/external/music/experiments/accuracy-20261203/guitar-fx/songs/vaundy-zero.json`
- Confidence: low for exact original effects or settings. Transfer to Archetype AUs was weaker than fixed rules, and separation reduced controlled-render accuracy. The archived separation review is not listening-verified.
- Reviewer: pending the user's ear; no human listening or QC hardware validation was performed. No preset was applied.

## 2026-12-05 rehearsal package evidence

- Source: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/vaundy-zero/source/input.flac`, SHA-256 `9124c8aa5c148d68e7a8dfb4161dd3e4fcf15c443696d8f9e8353cca4517301b`; retained prepared interval 0–236.588 s. Original delivered stem hashes match all 4 November 28 validation receipts; separation listening remains unreviewed.
- Analyst: Codex, local normal song-agent and Studio/Tone model/measurement outputs at producer commit `3f69de3ea871dc0f240970879bd5704c9f35b2ff`; evidence review and artifact verification, not new separation or human musical annotation. User-confirmed 105 BPM, first-downbeat candidate 0.796 s (model confidence 0.250), fixed 4/4, four grid steps per beat.
- Candidate arrangement: 105 bars, 14 initial / 14 refined section rows, global and model-assisted key candidate A minor, 23 arrangement chord events and 287 DSP chord events. The normal band-live arrangement completed. Full PDF 35 pages, guitar TAB 14, keys staff 9; PDF/MusicXML parsed and PDF pages rendered for layout review.
- Tone evidence: one 76–80 s library-DI Nolly X audition, proxy loss 0.13751 → 0.11911. 8 candidate vocal FX windows, 0 unconfirmed; preset files were generated with the verified Mantra binary builder. This is starting-value evidence only.
- The prior 2026-11-28 QC guide gives D major; both current classifiers give A minor. The MiniFreak choir-pad role covers detected vocal-harmony candidates; original synth patch matching is unconfirmed, as the archive has no isolated synth stem.
- Files: `/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/vaundy-zero/package/README.md`, `comparison.json`, `section-map.md`, `chord-chart.md`, `listen-check.ko.pdf`, `arrangement/`, and `tone/`; original sealed evidence index `/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/vaundy-zero/package/evidence-index.json`. Shared comparison report: `/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/REPORT.md`.
- Confidence: high in file identity and counts, uncalibrated and provisional for musical labels, note events, fingering and tone. Reviewer: independent reviewer and user pending; no human listening, QC/MIDI hardware control, or device/preset changes.

## Section-specific MiniFreak auditions (2026-12-05)

- Same retained recording SHA-256 `9124c8aa5c148d68e7a8dfb4161dd3e4fcf15c443696d8f9e8353cca4517301b`; prepared audio `/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/vaundy-zero/input-bundle/recording/audio.flac` (SHA-256 `9124c8aa5c148d68e7a8dfb4161dd3e4fcf15c443696d8f9e8353cca4517301b`).
- Analyst: Codex local automated evidence; full-song Mega-53 named output separation (model SHA-256 `fdc3451adf207dec813102f3e213c4031870eb2c9939eab6c36d33256ff250b5`); exact prepared clock and raw output hashes checked. Basic Pitch estimated MIDI, not a verified performance.
- Screen: 24/39 fixed six-second named synth windows rejected for low level or same-sample overlap with a non-keyboard model output. This does not establish source absence or purity.
- [Selection and source receipts](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/vaundy-zero/screen.json); [Korean audition list](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/vaundy-zero/LISTEN-KO.md); [round report](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/REPORT.md).
- Default full matcher and the PR69 opt-in adaptive mode use the same estimated phrase and frozen default factory bank; failed/unrun modes retained as unavailable. Machine metrics are distance to estimated audio, not original-patch truth.
- Prepared 228–234 s, Repeated passage candidate, Mega label synth, -51.6 dBFS (-16.9 dB relative), 8 estimated note spans: full=complete, adaptive=complete. Audition starting point: Mari Plays (Piano, full), spectral transport 0.315 octaves; [new preset copy](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/vaundy-zero/patches/section-01-full.vstpreset).
- Prepared 156–162 s, Bridge candidate, Mega label piano, -35.4 dBFS (-20.9 dB relative), 21 estimated note spans: full=complete, adaptive=complete. Audition starting point: Chapel Organ (Organ, adaptive), spectral transport 0.259 octaves; [new preset copy](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/vaundy-zero/patches/section-02-adaptive.vstpreset).
- [Reload and candidate hashes](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/vaundy-zero/evaluation.json).
- Confidence: low for actual source/patch identity; machine audition candidates only. Reviewer and human listening pending, no hardware import/transfer or existing preset change.
