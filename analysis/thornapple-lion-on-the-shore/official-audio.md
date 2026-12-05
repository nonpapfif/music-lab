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

## Vocal FX measurement candidates (2026-12-03)

- Stem: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/thornapple-lion-on-the-shore/local/bs-roformer-sw-fixed-installed/vocals.flac` (SHA-256 `4e3baf648f5a475ed12799ac9dbbfd613a1fda3555b4aaa8bc41840af794dbc9`).
- Matched recording source: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/thornapple-lion-on-the-shore/source/input.flac`; source manifest `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/thornapple-lion-on-the-shore/source.json`.
- Analyst: Codex, local 16 kHz stereo measurements and corrected schema-3 calibration (SHA-256 `11f8dc3db08d547f10294314140b879834a5d14d58b25749f67affe01053b44b`). Prior candidates are archived; this revision uses validated AU EQ labels and joint harmony mode/interval evidence.
- These are provisional recreation settings, not identified original FX or replacements for prior rehearsal presets.
- Times below start at the first sample of the retained recording.
- Two 16-second windows selected by highest stem RMS in each half; section labels are not listening-verified.

| Prepared time (s) | Signal measurements | Mantra starting candidate | Evidence |
| --- | --- | --- | --- |
| 96.0–112.0 | Side/mid -21.6 dB; best coherent lag 149 ms (prominence 0.025) | No positive model decision; dry comparison candidate only | [JSON](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/thornapple-lion-on-the-shore/official-audio/energy-window-1.json) · [Preset](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/thornapple-lion-on-the-shore/official-audio/energy-window-1.xml) |
| 274.0–290.0 | Side/mid -22.2 dB; best coherent lag 82 ms (prominence 0.047) | No positive model decision; dry comparison candidate only | [JSON](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/thornapple-lion-on-the-shore/official-audio/energy-window-2.json) · [Preset](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/thornapple-lion-on-the-shore/official-audio/energy-window-2.xml) |

- Confidence: low on original-song FX attribution; [corrected controlled-render report](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/REPORT.md) documents separated-domain misses, exact harmony ambiguity and weak correction controls. A lag is not a confirmed echo; no positive decision is not evidence of absence.
- Reviewer: automated exact field read-back through `build_mantra` on the legacy template and all 21 candidate dictionaries on a current 1.2.1 template. Real-song AU playback and human listening remain pending.

## Guitar effects measurement candidates (2026-12-03)

- Existing BS Roformer SW Fixed guitar estimate: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/thornapple-lion-on-the-shore/local/bs-roformer-sw-fixed-installed/guitar.flac`
- Stem SHA-256: `8190192e9f6eb798cd3e88acb53f4b1600b554f10a124684ea7db1f0e4961685`; analyzed 33/34 fixed windows; last classified window ends at 340.00 s. Quiet windows were not classified.
- Method: Codex guitar-fx worker, signal features and controlled-render-tuned classifier. Calibration uses human GuitarSet pickup recordings with known effects, not this recording's rig.
- Model SHA-256: `d8e08776215c3bd514cff7e19245c435a13aaa99dd956fb0ba75451bde519eae`
- Gain candidates across analyzed windows: crunch: 30/33, clean: 3/33. These are model classifications, not confirmed gain levels.
- Window-level effect estimates, measurements and QC starting values: `/Volumes/external/music/experiments/accuracy-20261203/guitar-fx/songs/thornapple-lion-on-the-shore.json`
- Confidence: low for exact original effects or settings. Transfer to Archetype AUs was weaker than fixed rules, and separation reduced controlled-render accuracy. The archived separation review is not listening-verified.
- Reviewer: pending the user's ear; no human listening or QC hardware validation was performed. No preset was applied.

## 2026-12-05 rehearsal package evidence

- Source: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/thornapple-lion-on-the-shore/source/input.flac`, SHA-256 `8597aa33c5bbab01ee5930b8ad5143345d771a19a4d8730e4afd078e83c63199`; retained prepared interval 0–340.250 s. Original delivered stem hashes match all 4 November 28 validation receipts; separation listening remains unreviewed.
- Analyst: Codex, local normal song-agent and Studio/Tone model/measurement outputs at producer commit `3f69de3ea871dc0f240970879bd5704c9f35b2ff`; evidence review and artifact verification, not new separation or human musical annotation. User-confirmed 124 BPM, first-downbeat candidate 0.756 s (model confidence 0.250), fixed 4/4, four grid steps per beat.
- Candidate arrangement: 177 bars, 23 initial / 23 refined section rows, global and model-assisted key candidate C minor, 45 arrangement chord events and 650 DSP chord events. The normal band-live arrangement completed. Full PDF 59 pages, guitar TAB 23, keys staff 15; PDF/MusicXML parsed and PDF pages rendered for layout review.
- Tone evidence: one 236–240 s library-DI Nolly X audition, proxy loss 0.20070 → 0.15808. 12 candidate vocal FX windows, 0 unconfirmed; preset files were generated with the verified Mantra binary builder. This is starting-value evidence only.
- Read-only visual inspection of the user’s 16-page guitar TAB PDF (SHA-256 `40fec1e96e1f06e7a864d87a6971e55dc48d254edb479ba9489a8f7d6e6a850f`), pages 1, 7, 8, confirms a swing marking, printed m.81–87 7/4, m.88 8/4 and return to common time. The generated uniform 4/4 grid cannot reproduce this. Printed bars have not been mapped to recording timestamps; correct the meter and swing before performance.
- Files: `/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/thornapple-lion-on-the-shore/package/README.md`, `comparison.json`, `section-map.md`, `chord-chart.md`, `listen-check.ko.pdf`, `arrangement/`, and `tone/`; original sealed evidence index `/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/thornapple-lion-on-the-shore/package/evidence-index.json`. Shared comparison report: `/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/REPORT.md`.
- Confidence: high in file identity and counts, uncalibrated and provisional for musical labels, note events, fingering and tone. Reviewer: independent reviewer and user pending; no human listening, QC/MIDI hardware control, or device/preset changes.

## Declared rhythm-clock validation — 2026-12-05 (repeat-aware review correction)

- Analyst: Codex, local Studio DSP replay and score-artifact verification; independent review
  reproduced the timing evidence. Reused the previous read-only reference TAB evidence
  (swing, printed m.81–87 = 7/4, m.88 = 8/4, return to 4/4), and verified the same source
  and all four staged stems against the rehearsal manifest by SHA-256.
- The reference PDF SHA-256 is `40fec1e96e1f06e7a864d87a6971e55dc48d254edb479ba9489a8f7d6e6a850f`.
  Independent review and subsequent read-only reinspection of pages 1, 4 and 5 confirm a
  forward repeat at m.9, first ending from m.41 through the backward repeat after m.60,
  and second ending beginning at m.61. Thus printed m.9–40 play twice, adding 32 performed
  measures (128 quarter beats, 61.935 s at 124 BPM) before the odd-meter passage.
  The first declared draft mistakenly used the printed measure numbers directly and
  placed the odd-meter passage about 62 s early; it is superseded and retained only as
  historical evidence.
- The corrected declaration retains quarter-note tempo 124 BPM and 2:1 swing, with the
  previous provisional 0.756 s anchor. The new 171-bar grid includes one pickup.
  Printed m.81–87 unfold to performed m.113–119, timeline bars 114–120
  (start candidate 217.530 s); printed m.88 becomes performed m.120 / timeline bar 121
  (241.240 s); printed m.89 becomes performed m.121 / timeline bar 122 (245.111 s).
- Replayed the independent review's separated-stem measurements byte-for-byte: joint
  bass/guitar four-bar template peak 217.470 s (normalized fit 0.814 vs 0.423 at the
  incorrect early window); interior first-beat guitar attacks within 20 ms 14/20 vs 7/20
  (median 8.19 vs 61.95 ms). Seven-beat bass pitch-class agreement 85.7% at the corrected
  window vs 19.2% early. The measured drum attacks at 217.496, 241.200 and 245.066 s are
  within 45 ms of the predicted changes; the return also has a nearby attack at 245.153 s.
  The opening drum attack at 0.746 s supports but does not prove the 0.756 s anchor.
  The return-figure guitar-only pitch template was inconclusive, so the return relies on
  the printed intervening bars and nearby transient evidence.
- A fresh Studio session re-exported the MusicXML, staff PDFs and guitar/bass TAB with
  the corrected changes. Nonimplicit measure/voice durations were checked, the actual
  MIDI signature changes are within 0.015 ms of the candidate clock, and MIDI/WAV
  durations agree within 0.021 ms. Meter changes are visible on full score PDF pages 39
  and 46, and on TAB pages 15 and 16. The sealed original rehearsal package is unchanged.
- Corrected evidence: `/Volumes/external/music/experiments/accuracy-20261203/meter-swing/revision2/`
  (`lion-map.json`, `lion-verification.json`, `lion-onsets-replay.json`,
  `lion-template-replay.json`); main `meter-swing/REPORT.md`. Corrected validation
  session: `revision2/lion-library/a07c32071a8a439cba1c91f558a8d8ff/480ac97372c6404faa81ed0283cd3ea1/`.
- Confidence: high in repeat count and declared-meter transfer; strong local signal
  support for the odd-meter passage location, not a human-verified downbeat label.
  Exact timings, actual pitches, fingering, and swing ratio of the performance still
  require review. Reviewer: independent review correction pending acceptance and
  user listening; no human listening or hardware validation.

## Section-specific MiniFreak auditions (2026-12-05)

- Same retained recording SHA-256 `8597aa33c5bbab01ee5930b8ad5143345d771a19a4d8730e4afd078e83c63199`; prepared audio `/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/thornapple-lion-on-the-shore/input-bundle/recording/audio.flac` (SHA-256 `8597aa33c5bbab01ee5930b8ad5143345d771a19a4d8730e4afd078e83c63199`).
- Analyst: Codex local automated evidence; full-song Mega-53 named output separation (model SHA-256 `fdc3451adf207dec813102f3e213c4031870eb2c9939eab6c36d33256ff250b5`); exact prepared clock and raw output hashes checked. Basic Pitch estimated MIDI, not a verified performance.
- Screen: 49/56 fixed six-second named synth windows rejected for low level or same-sample overlap with a non-keyboard model output. This does not establish source absence or purity.
- [Selection and source receipts](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/thornapple-lion-on-the-shore/screen.json); [Korean audition list](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/thornapple-lion-on-the-shore/LISTEN-KO.md); [round report](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/REPORT.md).
- Default full matcher and the PR69 opt-in adaptive mode use the same estimated phrase and frozen default factory bank; failed/unrun modes retained as unavailable. Machine metrics are distance to estimated audio, not original-patch truth.
- Prepared 12–18 s, Intro candidate, Mega label synth, -36.9 dBFS (-20.6 dB relative), 8 estimated note spans: full=complete, adaptive=complete. Audition starting point: Ember Organ (Organ, adaptive), spectral transport 0.019 octaves; [new preset copy](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/thornapple-lion-on-the-shore/patches/section-01-adaptive.vstpreset).
- Prepared 264–270 s, Verse candidate, Mega label synth, -34.3 dBFS (-19.5 dB relative), 58 estimated note spans: full=complete, adaptive=complete. Audition starting point: Twoism (Keys, adaptive), spectral transport 0.093 octaves; [new preset copy](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/thornapple-lion-on-the-shore/patches/section-02-adaptive.vstpreset).
- [Reload and candidate hashes](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/thornapple-lion-on-the-shore/evaluation.json).
- Confidence: low for actual source/patch identity; machine audition candidates only. Reviewer and human listening pending, no hardware import/transfer or existing preset change.
