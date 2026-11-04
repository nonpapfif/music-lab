# Automatic verification plan

Status: proposed implementation plan. The inventory and scoped checks below are evidence of
available tools, not a completed automatic reviewer or a verified five-part score.

## Start with existing tools

The first verification milestone does not require another model download. Reuse the installed
separation, transcription, beat, and rendering tools to measure what is missing. Follow the
[delivery priorities](requirements.md#delivery-priorities): start with guitar and keyboard, then
vocal effects, bass, and vocal notation. Lead-vocal note events are the first candidate for
one additional checkpoint if the baseline falls short. Keep the default per-song external
processing spend at zero.

| Job | Existing evidence path | Addition decision |
| --- | --- | --- |
| Separation and extra layers | SW Fixed, viperx, and Mega 53 are already present. Keep source and stem identity. | No general separator addition. Consider a specialist only for a reproduced problem with an essential layer. |
| Guitar | Tsumugi guitar notes, TabCNN string/fret candidates, and MuScriptor on selected passages. | Reuse TabCNN within its standard-tuning 0–19 fret scope. Choose economical grips in the arrangement module. |
| Keyboard, brass, and strings | Tsumugi other-instrument notes and a scoped MuScriptor comparison. | Measure whether MuScriptor adds useful independent evidence before evaluating another polyphonic model. |
| Vocal effects | Vocal stem, shared timeline, and documented Mantra capabilities. | Check cue timing and routing constraints before vocal notation. Verify actual tone only with a suitable render or recording. |
| Bass | Tsumugi bass notes and pYIN on clean single-line passages. | Use bass evidence for early keyboard conflict checks. No additional bass model for the initial score. |
| Lead vocals | Existing vocal stems, pYIN pitch/voicing evidence, and a MuScriptor voice candidate. The project has no integrated vocal-note worker. | Evaluate Tsumugi `vocal` first if note segmentation or pitch coverage is insufficient. pYIN remains a separate signal check when another method generates the notes. |
| Beat and bar positions | librosa beat/attack candidates and the installed Beat This! `final0` checkpoint. | Reuse the checkpoint on the original mix. Leave meter and irregular passages unresolved when the evidence disagrees. |
| Playability, notation, and effects | Arrangement constraints, score readback, rendered geometry, and documented device capabilities. | Use rules and measurable evidence. A text model review cannot establish acoustic similarity or actual hardware behavior. |
| Drums, deferred | Existing Tsumugi drum and MuScriptor onset candidates remain available. | Keep drum models, drum-specific tests, and the guide renderer out of the initial implementation. |

The [pitch research](../research/local-score-verification-2026-11-04/pitch-models.md) compares
checkpoint provenance, dependency constraints, and voice/polyphonic alternatives. The
[rhythm and evaluation research](../research/local-score-verification-2026-11-04/rhythm-and-evaluation.md)
covers beat tracking, drum references, and calibration data. Additional pitch trackers, Basic
Pitch, and larger beat models remain conditional experiments.

### Inventory and checks on 2026-11-04

- The host is Apple Silicon. The default `.venv` and `environments/muscriptor` both have Python
  3.12.15 and torch/torchaudio 2.11.0. The latter has MuScriptor 0.4.0, Beat This! 1.1.0, and
  ONNX Runtime 1.31.1. Keep those paths explicit; the default environment lacks those packages.
- The local MuScriptor-large weight is 5,465,642,136 bytes, in the Hugging Face snapshot
  `8809fdfbed2affa7ade94a7059e746e3880720e7`. Existing October 30 experiment logs record MPS
  runs on three guitar excerpts and a full mix. The mix produced voice and drum candidates.
  The outputs are unreviewed. The model is a selective cross-check, not the default whole-song
  worker. Use the explicit local checkpoint only within its
  [noncommercial model terms](https://huggingface.co/MuScriptor/muscriptor-large).
- The local `models/transcription/beat_this-final0.ckpt` is 81,058,141 bytes. It loaded and ran
  on CPU with URL loading disabled. An eight-second synthetic 120 BPM pattern produced finite
  beat and downbeat arrays, but they did not match the expected grid. This proves the local
  execution path only. Representative music must validate the grid before adoption.
- The installed pretty_midi 0.2.11.post0 rendered a pitched test note correctly. A drum-only
  test produced non-finite samples with `PrettyMIDI.synthesize`, the current worker's method.
  Record this limitation for the deferred drum work. It does not gate the initial four parts.
- The vendored Tsumugi source documents the `vocal` checkpoint, but the project worker
  currently uses only the installed guitar, bass, drum, and other-instrument checkpoints.
  The vendor's dependency declaration pins a different torch version. Test the candidate
  against the pinned project runtime before considering a dependency change.

These checks used existing local assets and synthetic inputs. They did not install models or
dependencies or call a paid processing endpoint.

## Keep a small review interface

The review module accepts the arrangement revision, its rendered artifacts, and the evidence
for the selected recording. It returns a report scoped to a part, measure, and recording-time
interval. The workflow reads that report to decide which artifacts need revision. Model-specific
timing, tolerances, and representation conversions stay inside the evidence implementation.

The caller supplies the recording identity, shared timeline revision, performer/device profile,
and model/input provenance. Report entries retain the comparison method, evidence, affected
role, measured difference, and reason for a pass, failure, or unresolved result. A changed
recording, timeline, or arrangement invalidates the affected comparisons. The same report
interface supports tests against synthetic evidence and real recordings.

1. **Check artifact identity and notation.** Read the exported MusicXML and MIDI back against
   the arranged events. Check pitches, durations, measure/part IDs, cue positions, guitar/bass
   TAB, and keyboard staff assignment. Check rendered geometry and audio validity separately.
   This round trip tests export fidelity, not musical correctness.
2. **Compare independent evidence.** Freeze observations from the original recording and
   relevant stems before testing a revision. Compare note pitch, attacks, and releases on
   the shared grid. Preserve the original key and report the unwarped timing
   differences. Do not give every note a separate time adjustment to make a score match.
   Two estimators using the same contaminated stem can agree on the same error. Cross-check
   important findings against the mix or an independent source when possible.
3. **Check retained musical roles.** Compare characteristic melody, riffs, groove, and essential
   harmony through the layer-to-performer assignments. A brass line moved to keyboard can
   pass despite a timbre difference. Record intentional reductions separately from missing
   evidence and unexpected omissions. Do not penalize performance-oriented voicings merely
   for changing a nonessential note or register.
4. **Check playability and sound changes.** Use the arrangement module's fingering, hand,
   bass/keyboard, range, and simultaneous-playing constraints. Compare feasible alternatives
   to assess movement and effort. Validate effect cue timing and documented equipment limits.
   Tone, pedal timing, and switching that depend on the actual rig remain unverified without
   a captured device output or rehearsal evidence.
5. **Compare revised passages again.** Propose changes only where evidence identifies a
   specific problem. Recheck the affected scope against the same frozen evidence and criteria.
   Accept a change only if it resolves the finding without losing essential material or
   introducing new conflicts. Retain unresolved findings and stop when repetition produces
   no new evidence.

The musical comparison report records measurement coverage and uncertainty. File validity,
automated musical comparison, human listening, and rehearsal findings remain distinct. A
pass on one dimension never marks the other dimensions complete.

## Prove the reviewer before using it unattended

Use known events and synthetic mixes to exercise the review interface. Deliberately alter pitch,
octave, onset, duration, hand assignment, and effect timing; remove a required
passage or use the wrong recording revision. Verify that clean cases pass and altered cases
point to the correct part and interval. Include approved role substitutions and sparse voicings
so the checker does not reject musically valid arrangements.

Then test held-out annotated excerpts with realistic timbre, distortion, bleed, tempo changes,
and expressive timing. Choose tolerances per part and failure type before evaluating the
held-out set. Report missed errors, false alarms, and unresolved coverage. A single global
similarity percentage is not an acceptance gate.

Add a checkpoint only if an existing path misses a material requirement, a pinned local
candidate improves the held-out result, and its licensing, memory, time, and CPU/MPS behavior
fit the existing machine. Keep package and weight provenance, explicit local paths, and
offline inference checks. Do not rely on a model alias that can fetch weights during a song run.

## Use the test supervisor for development validation

The Python controller runs finite local tests and persists the exact tested source, inputs,
criterion versions, output evidence, and child exit records. Luna low chooses the next
necessary test; Sol medium implements the focused check or fix; Astra medium independently
reviews the evidence and decides whether the milestone advances. Verify that the configured
models can run before deployment. These are development roles, separate from per-song audio
models and their cost policy.

Start with the existing audit regressions and the reviewer's known-answer checks. Advance to
representative guitar and keyboard passages, then a full-song run for the approved scope.
A song's proposed arrangement revision is data. Development fixes follow the repository's
isolated branch and review workflow. Stop when the acceptance criteria are met or a blocker
is confirmed. Preserve evidence if a process or result identity is uncertain.
