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

## Vocal FX measurement candidates (2026-12-03)

- Stem: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/samurai-heart/local/bs-roformer-sw-fixed-installed/vocals.flac` (SHA-256 `e23f726b9d67ab2105f5434658b3e81520f38dded4f33abe2deda364595f7ca8`).
- Matched recording source: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/samurai-heart/source/input.flac`; source manifest `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/samurai-heart/source.json`.
- Analyst: Codex, local 16 kHz stereo measurements and corrected schema-3 calibration (SHA-256 `11f8dc3db08d547f10294314140b879834a5d14d58b25749f67affe01053b44b`). Prior candidates are archived; this revision uses validated AU EQ labels and joint harmony mode/interval evidence.
- These are provisional recreation settings, not identified original FX or replacements for prior rehearsal presets.
- Times below start at the first sample of the retained recording.
- Two 16-second windows selected by highest stem RMS in each half; section labels are not listening-verified.

| Prepared time (s) | Signal measurements | Mantra starting candidate | Evidence |
| --- | --- | --- | --- |
| 56.0–72.0 | Side/mid -11.9 dB; best coherent lag 77 ms (prominence 0.009) | No positive model decision; dry comparison candidate only | [JSON](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/spyair-samurai-heart/official-mv-2011/energy-window-1.json) · [Preset](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/spyair-samurai-heart/official-mv-2011/energy-window-1.xml) |
| 107.0–123.0 | Side/mid -10.6 dB; best coherent lag 83 ms (prominence 0.011); strongest side/lead interval -3 semitones (frame fraction 0.34) | Harmony -3 chromatic semitones | [JSON](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/spyair-samurai-heart/official-mv-2011/energy-window-2.json) · [Preset](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/spyair-samurai-heart/official-mv-2011/energy-window-2.xml) |

- Confidence: low on original-song FX attribution; [corrected controlled-render report](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/REPORT.md) documents separated-domain misses, exact harmony ambiguity and weak correction controls. A lag is not a confirmed echo; no positive decision is not evidence of absence.
- Reviewer: automated exact field read-back through `build_mantra` on the legacy template and all 21 candidate dictionaries on a current 1.2.1 template. Real-song AU playback and human listening remain pending.

## Guitar effects measurement candidates (2026-12-03)

- Existing BS Roformer SW Fixed guitar estimate: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/samurai-heart/local/bs-roformer-sw-fixed-installed/guitar.flac`
- Stem SHA-256: `8602fe4462d3ee582f23bf07e4ce35c1daffd89676b595378b9c6b2e4dc596c6`; analyzed 19/22 fixed windows; last classified window ends at 200.00 s. Quiet windows were not classified.
- Method: Codex guitar-fx worker, signal features and controlled-render-tuned classifier. Calibration uses human GuitarSet pickup recordings with known effects, not this recording's rig.
- Model SHA-256: `d8e08776215c3bd514cff7e19245c435a13aaa99dd956fb0ba75451bde519eae`
- Gain candidates across analyzed windows: crunch: 16/19, edge: 3/19. These are model classifications, not confirmed gain levels.
- Window-level effect estimates, measurements and QC starting values: `/Volumes/external/music/experiments/accuracy-20261203/guitar-fx/songs/samurai-heart.json`
- Confidence: low for exact original effects or settings. Transfer to Archetype AUs was weaker than fixed rules, and separation reduced controlled-render accuracy. The archived separation review is not listening-verified.
- Reviewer: pending the user's ear; no human listening or QC hardware validation was performed. No preset was applied.

## 2026-12-05 rehearsal package evidence

- Source: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/samurai-heart/source/input.flac`, SHA-256 `0c36c2c0ff1d20dc0c1dae26ca0df6e5d445be4fa112d4f72b9f0b70dd1ae92f`; retained prepared interval 0–214.715 s. Original delivered stem hashes match all 4 November 28 validation receipts; separation listening remains unreviewed.
- Analyst: Codex, local normal song-agent and Studio/Tone model/measurement outputs at producer commit `3f69de3ea871dc0f240970879bd5704c9f35b2ff`; evidence review and artifact verification, not new separation or human musical annotation. User-confirmed 113 BPM, first-downbeat candidate 2.849 s (model confidence 0.655), fixed 4/4, four grid steps per beat.
- Candidate arrangement: 102 bars, 14 initial / 14 refined section rows, global and model-assisted key candidate D# major, 30 arrangement chord events and 328 DSP chord events. The normal band-live arrangement completed. Full PDF 34 pages, guitar TAB 13, keys staff 9; PDF/MusicXML parsed and PDF pages rendered for layout review.
- Tone evidence: one 124–128 s library-DI Nolly X audition, proxy loss 0.11765 → 0.10472. 7 candidate vocal FX windows, 1 unconfirmed; preset files were generated with the verified Mantra binary builder. This is starting-value evidence only.
- The prior 112 BPM guide and the 113 BPM confirmed rehearsal grid differ. The prior guide describes a 126–144 s guitar solo; the new automatic section label around 123.9–145.1 s is chorus, pending listening. The last 210–214.715 s vocal stem has RMS 1.811228261e-9 full scale; the producer abstained with a silent-signal error. DJ/programmed sound isolation remains unresolved.
- Files: `/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/samurai-heart/package/README.md`, `comparison.json`, `section-map.md`, `chord-chart.md`, `listen-check.ko.pdf`, `arrangement/`, and `tone/`; original sealed evidence index `/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/samurai-heart/package/evidence-index.json`. Shared comparison report: `/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/REPORT.md`.
- Confidence: high in file identity and counts, uncalibrated and provisional for musical labels, note events, fingering and tone. Reviewer: independent reviewer and user pending; no human listening, QC/MIDI hardware control, or device/preset changes.

## Section-specific MiniFreak auditions (2026-12-05)

- Same retained recording SHA-256 `0c36c2c0ff1d20dc0c1dae26ca0df6e5d445be4fa112d4f72b9f0b70dd1ae92f`; prepared audio `/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/samurai-heart/input-bundle/recording/audio.flac` (SHA-256 `0c36c2c0ff1d20dc0c1dae26ca0df6e5d445be4fa112d4f72b9f0b70dd1ae92f`).
- Analyst: Codex local automated evidence; full-song Mega-53 named output separation (model SHA-256 `fdc3451adf207dec813102f3e213c4031870eb2c9939eab6c36d33256ff250b5`); exact prepared clock and raw output hashes checked. Basic Pitch estimated MIDI, not a verified performance.
- Screen: 13/35 fixed six-second named synth windows rejected for low level or same-sample overlap with a non-keyboard model output. This does not establish source absence or purity.
- [Selection and source receipts](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/samurai-heart/screen.json); [Korean audition list](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/samurai-heart/LISTEN-KO.md); [round report](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/REPORT.md).
- Default full matcher and the PR69 opt-in adaptive mode use the same estimated phrase and frozen default factory bank; failed/unrun modes retained as unavailable. Machine metrics are distance to estimated audio, not original-patch truth.
- Prepared 150–156 s, Verse candidate, Mega label synth, -35.1 dBFS (-9.7 dB relative), 29 estimated note spans: full=complete, adaptive=complete. Audition starting point: FeinerStrings (Strings, full), spectral transport 0.223 octaves; [new preset copy](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/samurai-heart/patches/section-01-full.vstpreset).
- Prepared 156–162 s, Chorus candidate, Mega label synth, -35.3 dBFS (-11.9 dB relative), 30 estimated note spans: full=complete, adaptive=complete. Audition starting point: Chapel Organ (Organ, adaptive), spectral transport 0.555 octaves; [new preset copy](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/samurai-heart/patches/section-02-adaptive.vstpreset).
- [Reload and candidate hashes](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/samurai-heart/evaluation.json).
- Confidence: low for actual source/patch identity; machine audition candidates only. Reviewer and human listening pending, no hardware import/transfer or existing preset change.
