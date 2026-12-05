# Romantic Punch — Sleepwalk (feat. Lee Hyuk)

Studio recording on *Midnight Cinderella*, released June 4, 2010. The full upload runs
3:39.406. Times below start at the first sample. [Official audio](https://www.youtube.com/watch?v=oakowtTl0G8) · [Release](https://music.apple.com/us/song/1568986541) · [Featured artist credit](https://music.bugs.co.kr/track/2006057)

## Coverage and source

- Completed on December 1, 2026: full-mix listening analysis by Gemini for Mac (Hydrogen) using the attached MP3. The pass covered form, arrangement, guitar/keyboard texture, vocal layering and rehearsal cues.
- External directory: `/Volumes/external/music/archive/music-copy-lab-runs/runs/romantic-punch-sleepwalk-2010/`.
- Attached file: `gemini-input.mp3`, SHA-256 `4c6cd6b251e7764c97a76f4e6315dabd31f2f231fea486ae648151e4c56418fd`.
- Original upload: `source.webm`, SHA-256 `8711102ba6a7eb9e20585b58510726c6f0eeb42d0b996dbdfc907c209b2708cf`. The decoded stereo reference and provenance are in `input.flac` and `source.json`.

## Tempo

Use **160 BPM** as the starting click. Full-track onset autocorrelation gives 159.91–160.00 BPM across two-, four-, eight- and sixteen-beat lags. Four independent excerpts also center near 160 BPM. The slow pulse is about 80 BPM. Method, software version and individual estimates are in `tempo-check.json` next to the audio.

Gemini estimated 138–142 BPM and described a driving 4/4 feel. Use the measured tempo for rehearsal. Meter and the location of bar one still need a count against the recording.

## Gemini section map

Times and instrument labels are Gemini's estimates from the stereo mix. The tempo check did not verify the section boundaries. No stem or human listening review is recorded.

| Time | Section | Instrumental and vocal changes reported by Gemini |
| --- | --- | --- |
| 0:00–0:23 | Intro | Bright overdriven guitar arpeggio alone at first. The band enters around 0:05 with bass, kit, wide rhythm guitars and a higher melody. |
| 0:23–0:49 | Verse 1 | Palm-muted guitar, bass and a tighter hi-hat/snare pattern leave space for one exposed vocal. The faint high pluck could be guitar or keys. |
| 0:49–1:02 | Pre-chorus 1 | Guitar chords sustain and cymbal accents build. A possible vocal double enters near 0:59. |
| 1:02–1:29 | Chorus 1 | Wide distorted guitars and stacked vocals fill the mix. A sustained layer sits under the chords. The answering phrase near 1:24 has an uncertain source. |
| 1:29–1:56 | Verse 2 | Muted guitar and a single lead vocal return. Gemini reported a short vocal echo around 1:41. |
| 1:56–2:10 | Pre-chorus 2 | Open chords and drum fills build again. The last vocal pickup sounds thicker. |
| 2:10–2:51 | Extended chorus | Two refrain cycles with broad rhythm guitars, cymbals, sustained backing texture and layered vocals. |
| 2:51–3:19 | Bridge | The texture thins to an arpeggio, a warm sustained layer and an exposed vocal. The band rebuilds around 3:05, with a high vocal and fill before the return. |
| 3:19–3:39 | Final chorus and outro | Full band and stacked vocals return. Gemini identified a group-chant texture near 3:31 and a final ensemble stop with ring-out. |

## Rehearsal use and open questions

- Try the guitar releases and drum changes together at 0:23, 1:29 and 2:51. Check each transition against the record before putting it on a cue sheet.
- For the chorus, give one singer the melody and try the second voice in unison or at the octave. This is a rehearsal arrangement. Individual singer assignments and harmony intervals remain unverified.
- The high guitar and keys overlap. The recording analysis supports trying a quiet sustained keyboard part under the chorus. The exact patch, guitar effect and number of overdubs remain uncertain.

## Local band rehearsal draft (December 5, 2026)

- Analyst: Codex. Method: local signal measurements, default fresh six-output SW separation,
  Basic Pitch/DSP transcription, and the normal Studio `band-live` arrangement from
  `tools/song_agent.py run --kind studio --bpm 160 --guitar-tone` with an explicit DI library.
  Executing commit `c72a5764a8c5b6728a95ed444ce169bb2bdc0add`. Evidence review of
  the December 1 Gemini (Hydrogen) stereo-mix listening report above; no new machine
  audio-language-model or human listening.
- Source: `input.flac` in the corrected external directory, SHA-256
  `6def03831350bd964f865ac963306e0fe0f5d6b77b86534a5f09656e3fb1c452`.
  Prepared timeline has 9,675,789 stereo frames at 44,100 Hz, trim offset 0, and
  a 160 BPM grid. Proposed first downbeat 0.267410 s, confidence 0.25 (uncertain).
  The 148 score bars include a preroll at bar 1. C major is a converging key
  candidate, not a verified key.
- Prepared-audio section candidates: the initial and refined maps both have 17
  regions. Against Gemini's 23, 49, 62, 89, 116, 130, 171 and 199 s starts, the
  nearest local starts are 27.267, 51.267, 63.267, 87.267, 120.267, 132.267,
  171.267 and 189.267 s. Local role names conflict particularly at 132.267
  (verse) and 171.267 (chorus); the final chorus start differs by 9.73 s.
  Keep the earlier listening-map cues pending a count against the recording.
- 0–5 s: median SW guitar bar RMS is −32.0 dBFS, −0.3 dB relative to the mix.
  This supports guitar dominance; the aggregate guitar stem does not identify
  overdubs. Raw note candidates include repeated MIDI 48 and 79; exact arpeggio
  pitch, string position and attack need listening. 0–12 s signal-only FX gives
  a crunch/overdrive candidate. 23–49 s and 89–116 s: palm muting is Gemini's
  reported performance description, not a confirmed technique detection.
- 62–89, 130–171 and 199–216 s: piano-class SW median bar RMS −28.2, −27.0
  and −27.1 dBFS (verse 1 −33.3 dBFS); raw piano-class note spans ≥0.5 s count
  35, 66 and 19 respectively. These are model-output measurements, not
  verified synth identity or pitch/releases. A quiet hand-played sustained
  keyboard part is the proposed chorus role.
- 140–144 s: Nolly X local inverse proxy using library DI
  `00_Rock1-130-A_solo.wav` reduces measured feature loss from 0.1835465 to
  0.1141838 after reload. The library DI independence and actual QC equivalence
  remain unverified. Native candidate blocks and A/B WAVs are linked in the
  report. The signal-only guitar FX steps report no delay in the containing
  window although the proxy selects delay; verify by bypass A/B. Signal-only
  Mantra windows suggest reverb, not confirmed delay, harmonizer or backing
  vocal intervals. The default SW separation cannot independently name synth,
  so its MiniFreak step is explicitly unconfirmed.
- Whole song: 749 assigned machine decisions and 570 uncertain source regions.
  The DFT/spectral and model-assisted chord candidates cover 147/148 and
  78/148 bars; they agree on the first exact step/symbol in 48 of 78 shared bars.
  The draft includes guitarist, keys, bass and drum PDF/MusicXML, guitar and
  bass TAB, practice guides, cue sheet, two chord estimates and separate
  section comparison. Mechanical string/fret/pitch checks pass; 116 guitar
  onset groups exceed the preferred two-fret span, and 14 keyboard groups
  exceed six voices. The score-geometry review flags rather than silently
  changes them.
- Files:
  `/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/romantic-punch-sleepwalk/`
  (`REPORT.md`, `song-agent-default/run.json`, immutable step receipts,
  `scores/`, `guide-audio/`, `section-map.md`, `chord-chart.md`,
  `rehearsal-cues.md`, `tone-candidates/`, `listening-checks/`).
  Confidence: high for source identity, clock and static artifact checks;
  uncalibrated/low for musical correctness and original gear. Reviewer:
  pending independent review and user listening; no hardware changes or
  play-through verified.

### Named synth follow-up (December 5, 2026)

- Analyst: Codex, separate local Mega-53 named-synth extraction on the same
  prepared full-track clock; normal Studio Tsumugi/spectrum arrangement, Basic
  Pitch raw spans and MiniFreak V software audition. This does not replace the
  default SW separation or primary score. Evidence:
  `synth-supplement/stems/manifest.json`, `synth-supplement/arrangement.json`,
  `synth-supplement/excerpt.json` and `synth-supplement/match/manifest.json`
  inside the package directory above.
- The named synth output is extremely weak. Median bar RMS for 62–89,
  130–171 and 199–216 s is −79.8, −74.7 and −74.9 dBFS respectively.
  The selected 199–211 s window is −71.49 dBFS RMS, −60.72 dB relative to
  the prepared mix. Presence is unresolved: the separator may miss the
  sustained keyboard or isolate mostly bleed/artifacts. This is not a
  negative finding about the existence of keyboards in the recording.
- The separate Tsumugi candidate score contains 148 measures, 402 pitched
  elements and 56 assigned synth phrases; it is labeled
  `scores/synth-candidate-unverified.pdf`/MusicXML and must not be added to the
  primary keys part as a confirmed overdub. The MiniFreak reference MIDI uses
  62 contained Basic Pitch spans with seven boundary notes excluded.
  The 48-factory software comparison selected 60's Organ, with fresh-reload
  median distance 0.3997528 (A) to 0.3881120 (edited B); A/B files are in
  `tone-candidates/minifreak-weak-reference/`. This is feature matching to
  a weak candidate output and estimated performance, not proof of organ
  or original patch. Keep quiet hand-played sustain under the chorus as
  a rehearsal proposal until the actual keyboard layer and harmony are
  checked by ear.
- Confidence: high for the measured levels, matching execution and artifact
  identities; low/unconfirmed for synth presence, exact pitch and preset.
  Reviewer: pending independent review and user listening. No hardware or
  preset application.

## Section-specific MiniFreak auditions (2026-12-05)

- Same retained recording SHA-256 `6def03831350bd964f865ac963306e0fe0f5d6b77b86534a5f09656e3fb1c452`; prepared audio `/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/romantic-punch-sleepwalk/song-agent-default/recording/20261204T155107143959/bundle/audio.flac` (SHA-256 `40a2e78f28ed6f577e316623ad1d39ded3aa8937e070cca7d5083ba5643d9c5d`).
- Analyst: Codex local automated evidence; full-song Mega-53 named output separation (model SHA-256 `fdc3451adf207dec813102f3e213c4031870eb2c9939eab6c36d33256ff250b5`); exact prepared clock and raw output hashes checked. Basic Pitch estimated MIDI, not a verified performance.
- Screen: 34/38 fixed six-second named synth windows rejected for low level or same-sample overlap with a non-keyboard model output. This does not establish source absence or purity.
- [Selection and source receipts](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/romantic-punch-sleepwalk/screen.json); [Korean audition list](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/romantic-punch-sleepwalk/LISTEN-KO.md); [round report](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/REPORT.md).
- Default full matcher and the PR69 opt-in adaptive mode use the same estimated phrase and frozen default factory bank; failed/unrun modes retained as unavailable. Machine metrics are distance to estimated audio, not original-patch truth.
- Prepared 42–48 s, Verse candidate, Mega label synth, -42.2 dBFS (-29.6 dB relative), 24 estimated note spans: full=complete, adaptive=complete. Audition starting point: Default (Template, retrieval), spectral transport 0.315 octaves; [new preset copy](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/romantic-punch-sleepwalk/patches/section-01-retrieval.vstpreset).
- Prepared 150–156 s, Solo candidate, Mega label piano, -24.6 dBFS (-8.5 dB relative), 24 estimated note spans: full=complete, adaptive=complete. Audition starting point: Planar Picks (Keys, full), spectral transport 0.676 octaves; [new preset copy](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/romantic-punch-sleepwalk/patches/section-02-full.vstpreset).
- [Reload and candidate hashes](/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions/romantic-punch-sleepwalk/evaluation.json).
- Confidence: low for actual source/patch identity; machine audition candidates only. Reviewer and human listening pending, no hardware import/transfer or existing preset change.
