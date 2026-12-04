# Kenshi Yonezu · KICK BACK official MV

- Version ID `kick-back-official-mv-M2cckDmNLMI`. [Official MV](https://www.youtube.com/watch?v=M2cckDmNLMI)
- Times start at the beginning of the preserved MV excerpt. The excerpt covers 0.0–192.4 seconds.
- Source excerpt `/Volumes/external/music/archive/music-copy-lab/runs/mvsep-universe-kick-back-2026-10-20/KICK_BACK/reference/input.flac`
- Vocal stem `/Volumes/external/music/archive/music-copy-lab/runs/mvsep-universe-kick-back-2026-10-20/KICK_BACK/FLAC/vocals.flac`
- Excerpt SHA-256 `8cb8b01ce9d5f80430cb2c3a0beca54f50090e8ac9fd11079eac6d0bf873ea28`

## 0:09.5–0:19.4 intro chant

The earlier measurement put the median backing level 61.42 dB below the lead. The detector
reported 0.00 seconds of simultaneous pitch. A separate pitched backing line remains unconfirmed.

- Original analysis used local lead/backing separation and level and pitch measurements in
  the Mantra project. Analyst identity and detector version are unavailable in the saved JSON.
  [Measurement JSON](../../../mantra-kick-back-and-universe-reference/%EB%B6%84%EC%84%9D%20%EA%B7%BC%EA%B1%B0.json)
  · [Analysis scope](../../../mantra-kick-back-and-universe-reference/%EA%B5%AC%EA%B0%84%EB%B3%84%20%EC%82%AC%EC%9A%A9%ED%91%9C.md)
- Codex checked the saved measurements for this section and the excerpt's hash.
  Source manifest: `/Volumes/external/music/archive/music-copy-lab/runs/mvsep-universe-kick-back-2026-10-20/KICK_BACK/source.json`
- Confidence is high in the transcription of the saved metrics. Gemini audio analysis and human
  listening are pending.

Check the same measurement JSON first for other sections.

## Rehearsal tones

The prior Mantra set has 5 section presets under `~/Music/mantra-rehearsal-6songs-20261128/06-yonezu-kick-back`. Its cue sheet is the Markdown file at the root of `~/Music/mantra-rehearsal-6songs-20261128`. These settings are rehearsal choices.

## Additional existing reviews

For the 51.8–66.3 s vocal-harmony question, read the preserved audio-model response in `/Volumes/external/music/archive/music-copy-lab/runs/gpt-audio-kick-back-harmony-20261118/answer.txt` alongside its `request.json`. Whole-vocal observations are in `/Volumes/external/music/archive/music-copy-lab/runs/gpt-audio-kick-back-vocals-full-20261118/answer.txt`. They are prior model judgments, separate from the intro pitch measurement above.

## Vocal FX measurement candidates (2026-12-03)

- Stem: `/Volumes/external/music/archive/music-copy-lab/runs/mvsep-universe-kick-back-2026-10-20/KICK_BACK/FLAC/vocals.flac` (SHA-256 `40cda52bbfca3331c7adb4dbdfb47edf981062150e7bae4f027011a70c17776c`).
- Matched recording source: `/Volumes/external/music/archive/music-copy-lab/runs/mvsep-universe-kick-back-2026-10-20/KICK_BACK/reference/input.flac`; source manifest `/Volumes/external/music/archive/music-copy-lab/runs/mvsep-universe-kick-back-2026-10-20/KICK_BACK/source.json`.
- Analyst: Codex, local 16 kHz stereo measurements and corrected schema-3 calibration (SHA-256 `11f8dc3db08d547f10294314140b879834a5d14d58b25749f67affe01053b44b`). Prior candidates are archived; this revision uses validated AU EQ labels and joint harmony mode/interval evidence.
- These are provisional recreation settings, not identified original FX or replacements for prior rehearsal presets.
- Times below start at the first sample of the retained recording.
- Measured intro and first-chorus windows follow the prior checked time ranges above.

| Prepared time (s) | Signal measurements | Mantra starting candidate | Evidence |
| --- | --- | --- | --- |
| 9.5–19.4 | Side/mid 1.3 dB; best coherent lag 71 ms (prominence 0.009) | No positive model decision; dry comparison candidate only | [JSON](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/kenshi-yonezu-kick-back/official-mv/intro-chant.json) · [Preset](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/kenshi-yonezu-kick-back/official-mv/intro-chant.xml) |
| 51.8–66.3 | Side/mid -7.2 dB; best coherent lag 440 ms (prominence 0.043) | High shelf 7.4251 dB (weak source-only estimate) | [JSON](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/kenshi-yonezu-kick-back/official-mv/chorus-1.json) · [Preset](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/kenshi-yonezu-kick-back/official-mv/chorus-1.xml) |

- Confidence: low on original-song FX attribution; [corrected controlled-render report](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/REPORT.md) documents separated-domain misses, exact harmony ambiguity and weak correction controls. A lag is not a confirmed echo; no positive decision is not evidence of absence.
- Existing section-specific harmony/width candidates remain valid hypotheses. Any disagreement with this blind pass is unresolved; preserve them until a vocal A/B.
- Reviewer: automated exact field read-back through `build_mantra` on the legacy template and all 21 candidate dictionaries on a current 1.2.1 template. Real-song AU playback and human listening remain pending.


## Current-master rehearsal package (2026-12-05)

- Source: `/Volumes/external/music/archive/music-copy-lab/runs/mvsep-universe-kick-back-2026-10-20/KICK_BACK/reference/input.flac`; exact recorded SHA-256 above matched. Scope: 0–192.4 s of the retained MV excerpt.
- Analyst: Music Lab tools at `95c652a33ac9d1b4e8d143fde441485fa3425339` (code identical to master `c72a576`; preceding commits append song notes only). Fresh default SW separation, Basic Pitch/DSP evidence, model-assisted band-live arrangement, calibrated FX measurements and DI-library Nolly proxy match. Codex verified receipt/artifact hashes and score file structures. Reviewer: independent review and human listening pending; no calibrated musical confidence.
- [Draft package](/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/kenshi-yonezu-kick-back/README.md) contains guitar and bass TAB (PDF/MusicXML), keys, chord chart, section map, cues and guide. The onset-based 203.996 BPM, 4/4 grid has 165 bars and uncertain opening downbeat; check 102 BPM half-time interpretation and meter changes by ear. Only 123 ensemble chord candidates. The global key estimator proposed G# major, not a verified key across changing sections.
- Guitar proxy audition at 128–132 s: reported loss 0.56243 → 0.49085 after reload (not QC hardware equivalence). Seven Mantra window presets passed serialized-field readback; preserve the older section-specific presets, and compare the chant and first chorus with prior evidence before choosing a setting.
- MiniFreak matching abstained because the default model has no isolated synth stem. P2 staff contained 1922 pitched XML events while TAB contained 1730; review switches and possible dropped notes. Neither the score nor the proxy tone was human-verified.

## Documented vocal-entry cue correction (2026-12-05)

- Source: same official MV excerpt and saved prepared score clock as above. Codex reviewed the existing section-specific vocal measurements and labels; no new model listening or human boundary confirmation.
- Generated bars 9–17 start at 8.532798 s and are now labeled Intro chant candidate, corresponding to the documented 9.5–19.4 s vocal window. Generated bars 46–65 start at 52.063063 s and are now labeled First chorus candidate, corresponding to the documented 51.8–66.3 s window. These are cue-entry candidates, not claims that the entire machine section extends over the documented vocal window.
- The [revised section map](/Volumes/external/music/experiments/accuracy-20261203/package-qa-fixes-2/packages/kenshi-yonezu-kick-back/rehearsal/section-map.md), [machine cues](/Volumes/external/music/experiments/accuracy-20261203/package-qa-fixes-2/packages/kenshi-yonezu-kick-back/arrangement/cues.md) and generated scores use the same corrected names at the unchanged starts. All 741 physical player-bars and guide MIDI, WAV and practice FLAC hashes match the preceding QA-corrected arrangement.
- Method: software evidence review, explicit prepared-clock label edits, normal renderer replay and byte comparison; [QA report](/Volumes/external/music/experiments/accuracy-20261203/package-qa-fixes-2/REPORT.md). Confidence is high in clock/label agreement; listening and independent musical review are pending.

## Selected QA rehearsal delivery (2026-12-05)

- Same recorded source as above. The same 0–192.4 s prepared clock is retained. At bars 18 (19.121 s) and 34 (37.945 s), neutral Section candidate labels supersede the earlier chorus hypotheses; First chorus candidate remains at bar 46 (52.063 s). The stock-keybed screen also removes 23 impossible MiniFreak sounding slices.
- Analyst: Codex software/file evidence review of the saved QA and PR 80 evidence using the normal arrangement renderer. Confidence: verified file geometry and delivery consistency only; independent reviewer and human listening/hardware review pending.
- [Current delivery](/Volumes/external/music/experiments/accuracy-20261203/package-qa-fixes-3/packages/kenshi-yonezu-kick-back/README.md); [canonical catalog](/Volumes/external/music/experiments/accuracy-20261203/package-qa-fixes-3/PACKAGES.md); [QA report](/Volumes/external/music/experiments/accuracy-20261203/package-qa-fixes-3/REPORT.md). Earlier delivery links are historical.
