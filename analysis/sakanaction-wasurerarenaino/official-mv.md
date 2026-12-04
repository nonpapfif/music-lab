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

## Guitar tone transfer evidence — 2026-12-04


- Original recording: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/sakanaction-wasurerarenaino/source/input.flac` (SHA-256 `2d2ded05dd3c1644d4857d6f8d4346076fab2e6813efce44b4ebea0a0067fdc7`, same identity as above).
- Retained estimated guitar stem: `/Volumes/external/music/archive/rearrange/runs/four-song-fresh-20261128-QDyzGK/sakanaction-wasurerarenaino/local/bs-roformer-sw-fixed-installed/guitar.flac` (SHA-256 `a3f8121f4b2085d6efff65f5c4f3419bce1914c582f5e6780d562a11beb0afb3`).
- Analyst: Codex, read-only archived stem reuse, local AU renders and withheld spectral power transport.
  Excerpts were chosen by RMS, not listening-confirmed sections. The source performance and true rig
  are unknown; P3 is the search probe and P1 is the same exercise captured by the archived scene.

| Retained time | Scene prior | P3 transport v1 / v2 / default | Same-P1 transport v2 / QC prior / default |
|---|---|---:|---:|
| 56–60 s | 7F-E | 0.801 / 0.479 / 1.005 | 0.306 / 0.611 / 0.837 |
| 144–148 s | 7F-F | 0.557 / 0.567 / 0.949 | 0.418 / 0.537 / 0.670 |

- Evidence: `/Volumes/external/music/experiments/accuracy-20261203/tone-real-targets/REPORT.md`; per-excerpt receipts and audio under `/Volumes/external/music/experiments/accuracy-20261203/tone-real-targets/song/`.
- Confidence: measured machine distances in octaves (lower is closer), not physical chain
  identification, subjective listening or verified scene-to-section mapping. Reviewer pending;
  no human listening, hardware operation, preset replacement or QC-sheet change.

## MiniFreak real-target matcher evidence — 2026-12-04

- Analyst: Codex; local VST3 render search, fixed default 48-factory bank, retrieval, legacy
  full-24 and PR 69 adaptive-72. Existing estimated performance MIDI and audio were reused.
  Scores are independent spectral transport (octaves; lower closer) over all five fresh
  reload takes. Estimated stems and prior software patch bounces are separate domains.
  This is neither original-patch identification nor human listening.

The Wasure archive `wasurerarenaino-source-match-20261125` names the same official MV
but records a different retained source hash `cd8efacfdafbc2b1a4664198182b3138946b3f7861d8e97852324647924b23c4`.
Its source excerpt and clock are not hash-identical to the later full recording above.
The intro excerpt is labeled 13.5–19.1 s; exact official-video time for the saved chorus
phrase is not independently verified. The user-authored WasureMain_v3 software replay
on the old chorus MIDI measured .171 octave transport, 9.012 dB trajectory MAE and
.147 dominant spectral peak agreement; this is not a recovered original synth.
The approved Gossamer Strings preview has no saved aligned MIDI and was excluded.

- **wasure-intro-stem (archived phrase)**: retrieval / full / adaptive mean transport 0.227 / 0.230 / 0.326.
  Target: `/Volumes/external/music/archive/minifreak-lab/outputs/wasurerarenaino-source-match-20261125/intro/stem.wav` (SHA-256 `3db7004e4cb0453f566a0114357145c3dc0c50e8f7134bc596109955b9357e05`).
  MIDI: `/Volumes/external/music/archive/minifreak-lab/outputs/wasurerarenaino-source-match-20261125/intro/phrase.mid` (SHA-256 `1a9719bf335d5623b7869929d72aaa00d87114de9cce65d523f4f2c6bae1b63b`).
- **wasure-chorus-stem (archived phrase)**: retrieval / full / adaptive mean transport 0.246 / 0.249 / 0.245.
  Target: `/Volumes/external/music/archive/minifreak-lab/outputs/wasurerarenaino-source-match-20261125/chorus/stem.wav` (SHA-256 `73457c558a48a7812d65d2f217c3d003732d78c02c731b2bba751b1e1f185e97`).
  MIDI: `/Volumes/external/music/archive/minifreak-lab/outputs/wasurerarenaino-source-match-20261125/chorus/phrase.mid` (SHA-256 `266ce77cbb205c3757e294b24fc651f526f1988c6270b7426c8ffc1a4a56b35c`).
- **wasure-chorus-render (archived phrase)**: retrieval / full / adaptive mean transport 0.590 / 0.565 / 0.559.
  Target: `/Volumes/external/music/archive/minifreak-lab/outputs/wasurerarenaino-source-match-20261125/chorus/B.wav` (SHA-256 `62b8888d4e90e290a47dd55e452cf7c3cfbb5c5338be0fea0fee8241e31e77d7`).
  MIDI: `/Volumes/external/music/archive/minifreak-lab/outputs/wasurerarenaino-source-match-20261125/chorus/phrase.mid` (SHA-256 `266ce77cbb205c3757e294b24fc651f526f1988c6270b7426c8ffc1a4a56b35c`).

- Evidence: `/Volumes/external/music/experiments/accuracy-20261203/tone-real-targets/REPORT.md` and `/Volumes/external/music/experiments/accuracy-20261203/tone-real-targets/synth-repeat-scores.json`.
- Confidence: high in the recorded software metrics and saved reloads; low in original
  patch identity, performance MIDI accuracy on commercial stems and perceived tone.
  Independent reviewer and human listening pending. No hardware or preset application.
