# Design interview

Status: ongoing. Decisions below record the user's answers; implementation waits until the
design tree has no unresolved branches and the user confirms the shared understanding.
The requirements and architecture remain the design inputs, not completed runtime features.

## Established context

- A song-analysis request targets an arrangement for guitar, keyboard, bass, drums, and vocals.
- Additional recording layers are assigned to those five performers using playable substitutions,
  sounds, and effects. The recording's layers remain distinct from performance parts.
- Confirmed devices are Quad Cortex for guitar, MiniFreak for keyboard, and Mantra for vocals.
- Existing audio, models, results, and provenance are preserved during the redesign.

## Round 1: accepted

The user accepted all five recommendations and added a preference to minimise external paid work.
The score meaning is also recorded in
[ADR 0001](adr/0001-arranged-performance-parts.md).

| ID | Decision |
| --- | --- |
| Q1 | Default scores are the playable five-person arrangement; reference transcriptions are extra requested work. |
| Q2 | Assemble a full-song performance draft first, then revise it using listening and rehearsal feedback. |
| Q3 | Include device-specific effect chains, starting settings, and passage cues. Loadable preset files are outside the default scope. |
| Q4 | Deliver PDF and MusicXML, with guitar/bass TAB, drum notation, and vocal melody/rhythm/phrasing. |
| Q5 | External paid work can run automatically within an agreed per-song cap. Minimise that work; Q6 later sets the default cap to zero. |

## Round 2: accepted with one deferral

| ID | Decision |
| --- | --- |
| Q6 | Default per-song separately billed external-processing cap is zero. Prefer local processing for routine work. Report unresolved scope or a proposed paid option without submitting it. |
| Q7 | When layers conflict, preserve characteristic melody/riffs and groove, then essential harmony, then background pads and decoration. Record reductions. |
| Q8 | Transposition is not needed in the first version. Preserve the recording's key and leave transposition as a possible future feature. |
| Q9 | Prefer minimal, manually playable sound changes; consolidate sounds or assignments where necessary. MIDI-driven automatic switching is a later optional extension. |

The local-processing decision is recorded in
[ADR 0002](adr/0002-local-processing-with-zero-default-external-spend.md).

## Decision tree

```text
five-person reproduction
  arranged part scores [settled: Q1]
    layer-reduction priorities [settled: Q7]
    recording's key preserved; transposition deferred [settled: Q8]
    passage-specific reductions [per recording, within the settled priorities]
  draft then feedback [settled: Q2]
    practice-guide delivery [frontier: Q10]
    correction handoff [frontier: Q11]
  practical device guidance [settled: Q3]
    manually playable sound-change policy [settled: Q9]
    actual controls and routing [per recording; facts before concrete instructions]
  PDF/MusicXML/TAB [settled: Q4]
    notation/rendering checks [implementation verification, not a user preference]
  zero default external spend; prefer local processing [settled: Q6]
    nonzero budget and service allocation [only if later explicitly requested]
  selected recording identity [established requirement]
    default choice when no version is specified [frontier: Q12]
```

## Round 3: unresolved frontier

These are questions, not accepted defaults:

- Q10: Include a synthetic practice-guide MP3 for each performance part, intended for checking
  notes and rhythm rather than claiming to reproduce the original instrument tone?
- Q11: Accept corrections identified by part, measure or recording time, and the issue; update
  affected passages and linked score/effect artifacts while preserving valid reviewed work?
- Q12: Preserve a supplied recording link/version; when only a song name is supplied, prefer an
  official studio recording and ask only when artist/version selection is materially ambiguous?

## Facts to establish without asking the user

The earlier code inspection found four instrument candidate paths and no vocal-transcription path.
Existing score rendering lacks TAB and effect-cue output and is not musical validation.
Check actual capabilities before choosing implementations.

Read-only cost inspection found that the legacy `$5` setting covers estimated OpenAI token and
search costs within one run (`config.json:18`, `music_copy.py:172-184,194-195,230-255`).
It does not aggregate reruns or rehearsal revisions, and does not cover MVSep credits.
MVSep submission has no numerical spending-cap check (`scripts/mvsep_batch.py:145-177`).
An OpenAI budget of zero blocks those model requests; it does not create a complete local workflow.
Direct local separation, feature extraction, and note-estimation workers exist, while five-part
arrangement and reviewed notation still require implementation work.
No old price or credit estimate is treated as a current quote or authorised spending.
