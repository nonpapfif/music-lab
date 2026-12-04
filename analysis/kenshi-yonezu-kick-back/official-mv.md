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

## Guitar tone transfer evidence — 2026-12-04


- Original recording: `/Volumes/external/music/archive/music-copy-lab/runs/mvsep-universe-kick-back-2026-10-20/KICK_BACK/reference/input.flac` (SHA-256 `8cb8b01ce9d5f80430cb2c3a0beca54f50090e8ac9fd11079eac6d0bf873ea28`, same identity as above).
- Retained estimated guitar stem: `/Volumes/external/music/archive/music-copy-lab/runs/mvsep-universe-kick-back-2026-10-20/KICK_BACK/FLAC/guitar.flac` (SHA-256 `960d101068b4d38460feec33603f27989aa9891ae55dc79ac6365db4ad438c05`).
- Analyst: Codex, read-only archived stem reuse, local AU renders and withheld spectral power transport.
  Excerpts were chosen by RMS, not listening-confirmed sections. The source performance and true rig
  are unknown; P3 is the search probe and P1 is the same exercise captured by the archived scene.

| Retained time | Scene prior | P3 transport v1 / v2 / default | Same-P1 transport v2 / QC prior / default |
|---|---|---:|---:|
| 68–72 s | 7C-E | 0.184 / 0.222 / 0.965 | 0.571 / 0.538 / 0.291 |

- Evidence: `/Volumes/external/music/experiments/accuracy-20261203/tone-real-targets/REPORT.md`; per-excerpt receipts and audio under `/Volumes/external/music/experiments/accuracy-20261203/tone-real-targets/song/`.
- Confidence: measured machine distances in octaves (lower is closer), not physical chain
  identification, subjective listening or verified scene-to-section mapping. Reviewer pending;
  no human listening, hardware operation, preset replacement or QC-sheet change.
