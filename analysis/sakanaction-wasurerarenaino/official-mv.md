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

## 2026-12-03 live-arrangement experiment

- Analyst: arrangement-cover worker; method: fresh Studio auto transcription of the existing aligned local stems, followed by measured live-profile allocation and physical-staff evidence review. The baseline and candidate source phrases and 90-bar timelines were identical. Tempo was supplied at 86 BPM; the first downbeat remains estimated.
- Scope: the entire retained 0–248.69 s of the same recording (source SHA-256 matches above). Of 21 detected backing-harmony candidate phrases, containing 45 onset events on the analysis grid, the previous arrangement covered 0 events. The new five-piece live profile covers 42 of 45 across 20 phrases on the user's current guitar tone, while the full-time keyboardist retains the synth part. Core source attacks matched 4,108 of 6,972 before and 4,106 after. The two lost attacks were necessary single-note reductions of otherwise impossible 21-fret guitar chords at bars 85 and 88; the final physical-shape check found no violations.
- Outputs: `/Volumes/external/music/experiments/accuracy-20261203/arrangement-cover/user-final-render-v2/` contains review.json, the full and individual score PDFs/MusicXML, TAB, guide MIDI/audio and cues.md. The latter identifies each covered harmony by section and bar. The full score has 30 pages and the seven individual staff/TAB PDFs are readable by the PDF parser.
- Evidence limit: these are source-analysis fidelity measurements, not independently annotated backing-vocal ground truth. Confidence is high in the counted realized note events and modeled shape checks; the detected harmony, patch suitability, physical hand movement, and actual live performance still need listening/rehearsal verification. The previously extracted SW fixed BS-Roformer and Mega-53 stems remain marked not reviewed. Independent reviewer pending; no human listening or hardware changes.
- Reproduction, dataset results and caveats: `/Volumes/external/music/experiments/accuracy-20261203/arrangement-cover/REPORT.md`.

## 2026-12-03 independent-review correction

- The previous live arrangement metrics above describe the pre-review version. The reviewed fix preserves the lead singer, declared roles and strict skill limits and also checks four-finger guitar fretting positions, including interrupted barres.
- Replayed the identical 90-bar saved Studio source. Corrected backing coverage is 38 of 45 detected attacks (prior 42, baseline 0); core is unchanged from the prior 4,106 of 6,972. The corrected guitar checker reports three violations in the baseline, five in the prior candidate and zero in the corrected candidate. An independent parse of the corrected TAB MusicXML note durations found zero illegal fretting positions in 504 nonempty intervals.
- The corrected rehearsal package is `/Volumes/external/music/experiments/accuracy-20261203/arrangement-cover/review-fixes/user-render/`. Its full score and seven individual staff/TAB PDFs parsed successfully. See the current review-correction section of the experiment REPORT.md. Method remains evidence/metric review; actual backing-vocal identity, hand movements, tone and listening are unverified.

## Key evidence — 2026-12-03

- Source: the hash-verified original recording above, `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/sakanaction-wasurerarenaino/source/input.flac`; retained-audio interval 0–248.69 s. The computed source SHA-256 matches the note.
- Analyst: Codex, local spectral measurement and a frozen 24-key conditional ranker. Training and selection used public GTZAN/GuitarSet key annotations, not this song. The method pools tuning-adjusted chroma, low-register chroma, and triad votes. It uses no paid API or new stem separation.
- Global key candidate: **A major**. Whole-mix ranks (uncalibrated ranking scores, not probabilities): A major 6.684, F# minor 4.677, E major 4.370. Replacing the low-register chroma with the existing bass stem still selects A major. Previous Studio note-duration candidate: F# minor.
- Local and stem evidence: A major appears in 17 of 21 windows; 24–48 s ranks E major and 240–248.69 s ranks F# minor. Vocal and guitar stems choose A major, while the bass-only stem and the previous Studio note-duration method choose F# minor. Guitar stem low-register A weight is 0.430. Mix triad votes include E major (0.27), A major (0.17), and F# minor (0.15). A major and relative F# minor share the same diatonic pitch collection, so tonic resolution still needs listening.
- Existing estimated stems inspected read-only: vocals: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/sakanaction-wasurerarenaino/local/bs-roformer-sw-fixed-installed/vocals.flac` (SHA-256 `935282ff90b233f0ab71b626e320217bdc4464a25112ffa762c3a1e3f30a5cc0`); guitar: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/sakanaction-wasurerarenaino/local/bs-roformer-sw-fixed-installed/guitar.flac` (SHA-256 `a3f8121f4b2085d6efff65f5c4f3419bce1914c582f5e6780d562a11beb0afb3`); bass: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/sakanaction-wasurerarenaino/local/bs-roformer-sw-fixed-installed/bass.flac` (SHA-256 `554768bea34d7767168c9754e5a27796114815ce81a53aec429d7b8fe2e62dc7`).
- Evidence JSON: `/Volumes/external/music/experiments/accuracy-20261203/tempo-key/key-only/songs/sakanaction-wasurerarenaino.json`. Public benchmark: `/Volumes/external/music/experiments/accuracy-20261203/tempo-key/REPORT.md`.
- Confidence: moderately high for the global hypothesis; relative-minor ambiguity remains. **Reviewer: user pending.** No human listening or direct verification of local modulation boundaries was performed; these are model candidates, not confirmed key signatures.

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

## Guitar effects measurement candidates (2026-12-03)

- Existing BS Roformer SW Fixed guitar estimate: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/sakanaction-wasurerarenaino/local/bs-roformer-sw-fixed-installed/guitar.flac`
- Stem SHA-256: `a3f8121f4b2085d6efff65f5c4f3419bce1914c582f5e6780d562a11beb0afb3`; analyzed 23/25 fixed windows; last classified window ends at 248.69 s. Quiet windows were not classified.
- Method: Codex guitar-fx worker, signal features and controlled-render-tuned classifier. Calibration uses human GuitarSet pickup recordings with known effects, not this recording's rig.
- Model SHA-256: `d8e08776215c3bd514cff7e19245c435a13aaa99dd956fb0ba75451bde519eae`
- Gain candidates across analyzed windows: crunch: 16/23, edge: 4/23, clean: 3/23. These are model classifications, not confirmed gain levels.
- Window-level effect estimates, measurements and QC starting values: `/Volumes/external/music/experiments/accuracy-20261203/guitar-fx/songs/sakanaction-wasurerarenaino.json`
- Confidence: low for exact original effects or settings. Transfer to Archetype AUs was weaker than fixed rules, and separation reduced controlled-render accuracy. The archived separation review is not listening-verified.
- Reviewer: pending the user's ear; no human listening or QC hardware validation was performed. No preset was applied.

## MiniFreak retrieval replay (2026-12-03)

The archived 2026-11-25 analysis of the same official MV identifies the exposed intro pluck
at 13.5–19.1 s. Its source SHA-256 differs from the retained FLAC above; the evaluated
reference/MIDI pair is specifically the archived
`/Volumes/external/music/archive/minifreak-lab/outputs/wasurerarenaino-source-match-20261125/intro/`.
The MIDI was produced by approximate automatic transcription. The archived renders use
MiniFreak V 4.0.2.6369; live 5.1.2 initialization was initially blocked, then recovered.

The shared-activity retrieval replay (Codex, deterministic spectral measurement; independent
review and human listening pending) orders Wasure Funk Pluck, Plastic Pluck, Wasure Synth Brass.
The cached refined Wasure Funk Pluck candidate has an original reference distance of 0.2532,
versus 0.2871 for the unedited source. Audition-only copies and exact settings are under
`/Volumes/external/music/experiments/accuracy-20261203/synth-tone/song-candidates/intro/`.
This is moderate-confidence ranking evidence, not a confirmed instrument identity or an
approval to replace the user's saved brass or prechorus strings patch.

The normal matcher subsequently ran on installed MiniFreak V 5.1.2.6282 using the same
archived reference and approximate MIDI. The historical custom Wasure source bytes
were recovered from their verified serialized cache states; the other 11 source
preset hashes matched the originals. It selected Wasure Funk Pluck and revised six
settings (Osc2 coarse tune, ADSR attack/decay/release, FX1 amount/time).
A and B passed current settings, RMS, and reload-distance validation; the median
original reference distance fell from 0.27454 to 0.24595, with nonoverlapping reload
ranges. The fresh A/B, blind WAVs, and manifest are under
`/Volumes/external/music/experiments/accuracy-20261203/synth-tone/wasure-live-match-5.1.2/`.
The receipt is measured render evidence, not a human ear or hardware approval.

The final explicit `--factory-ranking shared` mode reproduced the same A/B improvement
with all 37 search cache entries reused and 18 fresh verification renders. Its separate
receipt is `/Volumes/external/music/experiments/accuracy-20261203/synth-tone/wasure-shared-mode-5.1.2/`.
The original ranking remains the default because separated held-out exact top-1 results
did not consistently improve.

## Known-MIDI hardware capture candidates (2026-12-04)

- Purpose: planned MiniFreak hardware and V recordings on exactly the same note-only MIDI,
  using the live brass and prechorus strings patches. These are capture stimuli, not
  confirmed original-song note annotations.
- Brass: previous approximate chorus MIDI at
  `/Volumes/external/music/archive/minifreak-lab/outputs/wasurerarenaino-source-match-20261125/chorus/phrase.mid`
  (SHA-256 `266ce77cbb205c3757e294b24fc651f526f1988c6270b7426c8ffc1a4a56b35c`),
  first 5 s, upper register at or above MIDI 60. Its archived timing is preserved in
  a constant 86 BPM MIDI with 22 retained notes.
- Strings: the dated MiniFreak handoff identifies the prechorus at 79–93 s. Codex
  reanalyzed the existing 14 s synth estimate
  `/Volumes/external/music/archive/minifreak-lab/outputs/bank7-ref-audit-20261129/02-wasu-strings_stem-synth_1m19-1m33.wav`
  (SHA-256 `a1cf25be087da72cd210111d422380263b9ecf3f85b4b644979d3f8106c82bcd`).
  Studio Basic Pitch estimated 69 total notes, 25 at or above MIDI 60. The first four
  nominal bars (11.163 s) of this excerpt retain 22 upper-register notes. This local
  archived source has not been newly aligned to the retained official FLAC.
- Both note-only stimuli have at most six simultaneous MIDI gates and omit program
  changes. Source and resulting MIDI hashes and exact selections are in
  `/Volumes/external/music/experiments/accuracy-20261203/recording-kit/ASSETS.json`.
  The strings extraction is a low-confidence musical hypothesis and shares a model
  with the future evaluator. Only the actual played MIDI is the exact command label.
- Analyst: Codex recording-kit worker; machine and source-receipt review only.
  The user has not listened to these candidates or captured any hardware audio.
  Independent review and confirmation of the exact MiniFreak patches remain pending.

## 2026-12-05 rehearsal package evidence

- Source: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/sakanaction-wasurerarenaino/source/input.flac`, SHA-256 `2d2ded05dd3c1644d4857d6f8d4346076fab2e6813efce44b4ebea0a0067fdc7`; retained prepared interval 0–248.686 s. All five delivered stem SHA-256 identities match the November 28 validation receipts. Separation listening remains unreviewed.
- Analyst: Codex, local normal song-agent and Studio/Tone model/measurement outputs at producer commit `3f69de3ea871dc0f240970879bd5704c9f35b2ff`; evidence review and artifact verification. User-confirmed 86 BPM, first-downbeat candidate 2.582 s (model confidence 0.743), fixed 4/4 and four grid steps per beat. Both global and model-assisted key candidates A major.
- Candidate arrangement: 90 bars, 13 initial / 13 refined section rows, 15 model-assisted chord events and 378 independent DSP chord events. The normal band-live arrangement completed with actual Tsumugi synth route, checkpoint SHA-256 `e836d5b30a29ad2301726aedb9ae348db927fbb4813359cdfb2e304ba3084501`. It assigned 84 synth phrases to Keys and 21 detected vocal-harmony candidate phrases to the existing guitar tone. These are machine allocations, not measured ground-truth coverage. Full score 30 pages, guitar TAB 12, dedicated keys staff 8; PDF/MusicXML parsed and PDF pages rendered for layout review.
- Guitar/Mantra: library-DI Nolly X audition 44–48 s, proxy loss 0.44682 → 0.34731; 9 Mantra candidate XML exports from schema-3 measurements. The guitar and vocals remain separated estimates; verify proxy settings and harmony by ear.
- MiniFreak: the normal song-agent matcher failed SIGSEGV in the native plugin. A standalone retry with identical 156–168 s reference, 89 fully contained estimated notes and copied verified cache completed, selected FeinerStrings, and passed A/B serialized-state reload checks. Median profile loss 0.26300 → 0.24540. Both preset bytes, MIDI and reference WAV match the December 3 prior audition. This is consistency on one window, not accuracy gain or exact original patch identity; the original stage remains failed in its receipt. User-selected WasureMain_v3 and Gossamer Strings are copied unchanged as comparisons.
- Files: `/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/sakanaction-wasurerarenaino/package/README.md`, `comparison.json`, `section-map.md`, `chord-chart.md`, `listen-check.ko.pdf`, `arrangement/`, and `tone/`. Original sealed evidence index `/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/sakanaction-wasurerarenaino/package/evidence-index.json`; separately recovered preset/AB evidence `/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/sakanaction-wasurerarenaino/package/tone/minifreak-retry/recovery-receipt.json`. Shared comparison report `/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/REPORT.md`.
- Confidence: high in file and replay identities/counts, uncalibrated for musical events, semantic boundaries, source-harmony labels and actual patch fidelity. Reviewer: independent reviewer and user pending. No human listening, hardware control or existing preset changes.

## Section-specific MiniFreak auditions (2026-12-05)

- Same retained recording SHA-256 `2d2ded05dd3c1644d4857d6f8d4346076fab2e6813efce44b4ebea0a0067fdc7`; prepared audio `/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/sakanaction-wasurerarenaino/input-bundle/recording/audio.flac` (SHA-256 `2d2ded05dd3c1644d4857d6f8d4346076fab2e6813efce44b4ebea0a0067fdc7`).
- Analyst: Codex local automated evidence; full-song Mega-53 named output separation (model SHA-256 `fdc3451adf207dec813102f3e213c4031870eb2c9939eab6c36d33256ff250b5`); exact prepared clock and raw output hashes checked. Basic Pitch estimated MIDI, not a verified performance.
- Screen: 6/42 fixed six-second named synth windows rejected for low level or same-sample overlap with a non-keyboard model output. This does not establish source absence or purity.
- [Selection and source receipts](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/sakanaction-wasurerarenaino/screen.json); [Korean audition list](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/sakanaction-wasurerarenaino/LISTEN-KO.md); [round report](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/REPORT.md).
- Default full matcher and the PR69 opt-in adaptive mode use the same estimated phrase and frozen default factory bank; failed/unrun modes retained as unavailable. Machine metrics are distance to estimated audio, not original-patch truth.
- Prepared 13–19 s, Verse candidate, Mega label synth, -27.9 dBFS (-10.0 dB relative), 38 estimated note spans: full=complete, adaptive=complete. Audition starting point: Mari Plays (Piano, adaptive), spectral transport 0.123 octaves; [new preset copy](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/sakanaction-wasurerarenaino/patches/section-01-adaptive.vstpreset).
- Prepared 108–114 s, Verse candidate, Mega label synth, -24.2 dBFS (-11.5 dB relative), 80 estimated note spans: full=complete, adaptive=complete. Audition starting point: Mari Plays (Piano, adaptive), spectral transport 0.136 octaves; [new preset copy](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/sakanaction-wasurerarenaino/patches/section-02-adaptive.vstpreset).
- [Reload and candidate hashes](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/sakanaction-wasurerarenaino/evaluation.json).
- Confidence: low for actual source/patch identity; machine audition candidates only. Reviewer and human listening pending, no hardware import/transfer or existing preset change.
