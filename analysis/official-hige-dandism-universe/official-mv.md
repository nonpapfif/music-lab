# Official HIGE DANdism — Universe

Recording: official music video · [source](https://www.youtube.com/watch?v=6lnS-8FVod4)

- Source ID: `universe-official-mv-6lnS-8FVod4-reanalysis-20261020`
- Audio: `/Volumes/external/music/archive/music-copy-lab/runs/universe-reanalysis-20261020/input.flac`
- Audio SHA-256: `bc51cd5c727e611801f87d31bbb7692983c3b5d3bc04299e2e197a0d2f46301f`
- Retained source interval: 31–315.00 s.

## Existing findings

Imported from the prior instrument map. Confidence below follows that map. See the cited evidence for each claim. Human listening was not verified for this import.

- **lead vocal** (confirmed). Official video identifies Satoshi Fujihara as Vocal/Piano. [Evidence](https://www.youtube.com/watch?v=6lnS-8FVod4)
- **programmed drums from recorded drum one-shots** (confirmed). Band explains sampling recorded hits and programming cymbal release and ghost notes. [Evidence](https://universe.ponycanyon.co.jp/interview/)
- **bass guitar** (confirmed). Narazaki describes recording and revising the bass line. [Evidence](https://universe.ponycanyon.co.jp/interview/)
- **electric guitar** (confirmed). Ozasa describes verse fills, chorus rhythm and revised recorded phrases. [Evidence](https://universe.ponycanyon.co.jp/interview/)
- **main acoustic console/spinet piano** (confirmed). White acoustic piano from Hiroshima is described as central to the recording. [Evidence](https://universe.ponycanyon.co.jp/interview/)
- **second acoustic console/spinet piano** (confirmed). Brown acoustic piano is stated to appear in the interlude between verses one and two. [Evidence](https://universe.ponycanyon.co.jp/interview/)
- **trumpet** (confirmed). Trumpet explicitly listed among recorded horns. [Evidence](https://universe.ponycanyon.co.jp/interview/)
- **flugelhorn** (confirmed). Flugelhorn explicitly listed among recorded horns. [Evidence](https://universe.ponycanyon.co.jp/interview/)
- **flugabone** (confirmed). Flugabone explicitly listed among recorded horns. [Evidence](https://universe.ponycanyon.co.jp/interview/)
- **backing vocal candidates** (probable). Band member Chorus roles are general personnel credits, not track-specific proof. [Evidence](https://www.youtube.com/watch?v=6lnS-8FVod4)
- between verses one and two: Second acoustic piano participation stated in interview.

## Prior evidence

- `/Volumes/external/music/archive/music-copy-lab/runs/universe-reanalysis-20261020/source.json`
- `/Volumes/external/music/archive/music-copy-lab/runs/universe-reanalysis-20261020/analysis.json`
- `/Volumes/external/music/archive/music-copy-lab/runs/universe-reanalysis-20261020/instrument-map.json`
- `/Volumes/external/music/archive/music-copy-lab/runs/mvsep-universe-kick-back-2026-10-20/Universe/source.json`
- `/Volumes/external/music/archive/music-copy-lab/runs/mvsep-universe-kick-back-2026-10-20/Universe/analysis.json`
- `/Volumes/external/music/archive/music-copy-lab/runs/mvsep-universe-kick-back-2026-10-20/Universe/separation-review.json`

## Open questions

- Credit and production evidence establishes recording participation, not audible regions.
- Two acoustic pianos cannot be independently restored with installed models.
- Trumpet, flugelhorn and flugabone are grouped; individual source recovery is unverified.
- Backing vocals require track-specific confirmation.
- No track-specific evidence confirmed organ, synth, strings or separate percussion.
- Included live DVD personnel must not be applied to this studio recording.
- MV boundaries are waveform-based; no direct listening verification is available.

## Rehearsal tones

The prior Mantra set has 5 section presets under `~/Music/mantra-rehearsal-6songs-20261128/05-higedan-universe`. Its cue sheet is the Markdown file at the root of `~/Music/mantra-rehearsal-6songs-20261128`. These settings are rehearsal choices.

## Timing draft

The audio-only pass for MV 6lnS-8FVod4 fitted 404 beats at 92.998 BPM (median error 6.05 ms). The report treats 4/4 as a working hypothesis and flags the intro and ending downbeats. Check the prepared time origin before transferring bar positions.

Source: `/Volumes/external/T7/music/music-copy-lab/runs/universe-blind-score-20261104-01/audio-first/analysis.json`.

## Vocal FX measurement candidates (2026-12-03)

- Stem: `/Volumes/external/music/archive/music-copy-lab/runs/universe-reanalysis-20261020/local/Universe/bs-roformer-sw-fixed-installed/vocals.flac` (SHA-256 `3bcaa3414cdc4229a43e30130368e00cf8ff067e3e231a4ee1d280f846934be8`).
- Matched recording source: `/Volumes/external/music/archive/music-copy-lab/runs/universe-reanalysis-20261020/input.flac`; source manifest `/Volumes/external/music/archive/music-copy-lab/runs/universe-reanalysis-20261020/source.json`.
- Analyst: Codex, local 16 kHz stereo measurements and corrected schema-3 calibration (SHA-256 `11f8dc3db08d547f10294314140b879834a5d14d58b25749f67affe01053b44b`). Prior candidates are archived; this revision uses validated AU EQ labels and joint harmony mode/interval evidence.
- These are provisional recreation settings, not identified original FX or replacements for prior rehearsal presets.
- Times below are prepared-stem / music times; add 31 s for the retained MV timeline.
- Verse/chorus boundaries, Major tonics and tempo follow existing rehearsal and timing evidence, not fresh key/tempo measurements.

| Prepared time (s) | Signal measurements | Mantra starting candidate | Evidence |
| --- | --- | --- | --- |
| 22.0–31.0 | Side/mid -17.3 dB; best coherent lag 88 ms (prominence 0.015) | Hall mix 0.40168, decay 0.42744, pre 35.654 ms; Doubler spread 54.597%, level -5.381 dB | [JSON](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/official-hige-dandism-universe/official-mv/verse-1.json) · [Preset](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/official-hige-dandism-universe/official-mv/verse-1.xml) |
| 61.0–71.0 | Side/mid -12.3 dB; best coherent lag 85 ms (prominence 0.021) | Chorus mix 0.55399, depth 0.6073 | [JSON](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/official-hige-dandism-universe/official-mv/chorus-1.json) · [Preset](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/official-hige-dandism-universe/official-mv/chorus-1.xml) |
| 216.0–226.0 | Side/mid -9.4 dB; best coherent lag 75 ms (prominence 0.026) | No positive model decision; dry comparison candidate only | [JSON](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/official-hige-dandism-universe/official-mv/final-chorus.json) · [Preset](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/official-hige-dandism-universe/official-mv/final-chorus.xml) |

- Confidence: low on original-song FX attribution; [corrected controlled-render report](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/REPORT.md) documents separated-domain misses, exact harmony ambiguity and weak correction controls. A lag is not a confirmed echo; no positive decision is not evidence of absence.
- Existing section-specific harmony/width candidates remain valid hypotheses. Any disagreement with this blind pass is unresolved; preserve them until a vocal A/B.
- Reviewer: automated exact field read-back through `build_mantra` on the legacy template and all 21 candidate dictionaries on a current 1.2.1 template. Real-song AU playback and human listening remain pending.


## Current-master rehearsal package (2026-12-05)

- Source: `/Volumes/external/music/archive/music-copy-lab/runs/universe-reanalysis-20261020/input.flac`; the exact recorded SHA-256 above matched. Retained-input clock 0–284 s maps to the official MV 31–315 s; add 31 s to all package timestamps.
- Analyst: Music Lab tools at `d6e20c4259081e6a60f12764e7cab6fff8fe5001` (code identical to master `c72a576`; preceding commits append song notes only). Fresh default SW separation, Basic Pitch/DSP evidence, model-assisted band-live arrangement, calibrated FX measurements and DI-library Nolly proxy match. Codex verified receipt/artifact hashes and score file structures. Reviewer: independent review and human listening pending; no calibrated musical confidence.
- [Draft package](/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/official-hige-dandism-universe/README.md) contains guitar/bass TAB (PDF/MusicXML), keys, chord and section candidates, cues and guide. The proposed 92.998 BPM agrees with the earlier audio-only tempo draft; 4/4 and the opening downbeat remain uncertain. 111 bars with only 28 ensemble chord candidates. The separate key estimator proposed C# major; not a verified progression.
- Guitar proxy audition at retained 256–260 s (MV 287–291 s): reported loss 0.23710 → 0.21057 after reload; not QC hardware equivalence. Ten Mantra window presets passed serialized-field readback. Compare the earlier section-specific rehearsal choices by ear before choosing alternatives.
- MiniFreak matching abstained because no synth was isolated; this is not evidence of absence. The recorded acoustic pianos and horns cannot be independently recovered from the default six-source stems. Verify role allocation, horn coverage, keyboard range and the incomplete chord chart in rehearsal; no prior preset was changed.

## Section-specific MiniFreak auditions (2026-12-05)

- Same retained recording SHA-256 `bc51cd5c727e611801f87d31bbb7692983c3b5d3bc04299e2e197a0d2f46301f`; prepared audio `/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/official-hige-dandism-universe/agent/recording/20261204T181253336199/bundle/audio.flac` (SHA-256 `b71524df51f4b392602b826f9ab4267afc1363eae7e39f3a516ddb9e00ef716a`).
- Analyst: Codex local automated evidence; full-song Mega-53 named output separation (model SHA-256 `fdc3451adf207dec813102f3e213c4031870eb2c9939eab6c36d33256ff250b5`); exact prepared clock and raw output hashes checked. Basic Pitch estimated MIDI, not a verified performance.
- Screen: 46/47 fixed six-second named synth windows rejected for low level or same-sample overlap with a non-keyboard model output. This does not establish source absence or purity.
- [Selection and source receipts](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/official-hige-dandism-universe/screen.json); [Korean audition list](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/official-hige-dandism-universe/LISTEN-KO.md); [round report](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/REPORT.md).
- Matcher not run due to coordinator wrap-up; no patch is provided. Prepared candidate windows only: 36–42 s (synth); 6–12 s (piano).
- Confidence: low for actual source/patch identity; machine audition candidates only. Reviewer and human listening pending, no hardware import/transfer or existing preset change.
