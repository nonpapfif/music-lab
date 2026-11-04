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
| Q5 | External paid work can run automatically within an agreed per-song cap. Minimise that work; the amount is not set. |

## Decision tree

```text
five-person reproduction
  arranged part scores [settled: Q1]
    layer-reduction priorities [frontier: Q7]
    transposition policy [frontier: Q8]
    passage-specific reductions and key choices [later: Q7/Q8 + selected recording]
  draft then feedback [settled: Q2]
    review coverage and correction handoff [later: verified capabilities and arrangement policies]
  practical device guidance [settled: Q3]
    sound-change policy [frontier: Q9]
    device-specific controls and live routing [later: Q9 + environment facts]
  PDF/MusicXML/TAB [settled: Q4]
    notation/rendering checks [later: verified capabilities]
  minimise external paid work [settled preference; Q5 policy accepted]
    numerical cap and insufficient-local-result action [frontier: Q6]
    service allocation and spending checks [later: Q6 + verified service costs/capabilities]
```

## Round 2: unresolved frontier

These are questions, not accepted defaults:

- Q6: Start with zero separately billed external API spending, and request a scoped budget change
  only if a useful unresolved target warrants it, or choose a small nonzero automatic cap?
- Q7: When five performers cannot preserve every simultaneous layer, prioritise characteristic
  melody/riffs and groove, then essential harmony, then background texture; document reductions?
- Q8: Start from the recording's key and propose a shared transposition for all five parts if
  the vocalist's range requires it; keep the chosen performance key explicit?
- Q9: Minimise sound changes and place manual changes where the performer can execute them;
  consolidate sounds if switching would interrupt playing, with automation as later optional work?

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
