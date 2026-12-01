# Design interview

Status: all twelve interview questions answered, with additional user-specified performance-economy
requirements recorded below. Awaiting confirmation of the combined shared understanding.
Implementation has not started. These documents describe requirements, not completed features.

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

## Round 3: accepted

| ID | Decision |
| --- | --- |
| Q10 | Include a synthetic practice-guide MP3 for each performance part to check notes and rhythm, without claiming the recording's original tone. |
| Q11 | Accept corrections by part, measure or recording time, and issue. Update affected passages and linked score/effect artifacts while retaining unaffected verified work. |
| Q12 | Preserve a supplied link or file as the reference. For song-name-only requests, prefer an official studio recording and ask only when artist/version selection is materially ambiguous. |

## Additional user requirements: performance economy

These were supplied directly by the user, not proposed defaults:

- Guitar: minimise hand travel for equivalent pitches and across chord changes. Start from
  familiar major, minor, seventh, add9, and comparable chord shapes.
- Guitar: a pressed-fret difference of three or more is invalid. Preserve the existing convention
  that open strings are excluded from that grip-span calculation.
- Keyboard: avoid the bassist's register and bass-line role. Prefer one hand and sparse voicings;
  both hands are for essential material that cannot reasonably be covered with one.
- Keyboard: one to three notes per hand is preferred, four is difficult and exceptional, and
  five or more is invalid. A simultaneous hand span is limited to one octave; no ninth-or-wider spans.
- Keyboard notation: right-hand staff above, left-hand staff below, aligned throughout the score.

See [ADR 0003](adr/0003-performance-economy-during-arrangement.md) and the detailed requirements.

## Decision tree

```text
five-person reproduction
  arranged part scores [settled: Q1]
    performance economy [settled: direct user requirements]
      economical guitar shapes and transitions [required]
      sparse keyboard voicings and bass-role separation [required]
      right-hand-above-left-hand keyboard staves [required]
    layer-reduction priorities [settled: Q7]
    recording's key preserved; transposition deferred [settled: Q8]
    passage-specific reductions [per recording, within the settled priorities]
  draft then feedback [settled: Q2]
    per-part synthetic practice MP3s [settled: Q10]
    scoped corrections with linked artifact updates [settled: Q11]
  practical device guidance [settled: Q3]
    manually playable sound-change policy [settled: Q9]
    actual controls and routing [per recording; facts before concrete instructions]
  PDF/MusicXML/TAB [settled: Q4]
    notation/rendering checks [implementation verification, not a user preference]
  zero default external spend; prefer local processing [settled: Q6]
    nonzero budget and service allocation [only if later explicitly requested]
  selected recording identity [established requirement]
    preserve supplied reference; official studio default otherwise [settled: Q12]
```

## Frontier and final confirmation

The product-policy frontier is empty. Recording-specific facts and implementation capabilities
still need evidence before concrete execution, and have not been assumed to be available.

The shared understanding to confirm is:

- A song-analysis request produces a playable five-person arrangement for guitar, keyboard, bass,
  drums, and vocals, including assignments of additional recording layers.
- Prefer local work, with zero separately billed external API spend by default.
- Deliver PDF/MusicXML part scores, guitar/bass TAB, per-part practice MP3s, an arrangement table,
  and device-specific sound/effect guidance covering vocals as well as instruments.
- Preserve melody/riffs and groove, then essential harmony, then background texture when reducing
  layers. Keep the recording's key and use manually playable sound changes.
- Prioritise economical guitar fingering and familiar chord shapes. Respect the pressed-fret span
  below three. Use sparse, compact keyboard voicings that leave the bass role to the bassist,
  prefer one hand, cap hand spans at an octave, and keep right-hand notation above left-hand notation.
- Produce a draft with visible uncertainty, then revise scoped passages from listening/rehearsal
  feedback. Technical artifact success is distinct from musical review.
- Preserve supplied recording versions; otherwise prefer an official studio version and resolve
  material selection ambiguity.
- Defer transposition, loadable preset-file creation, and MIDI-driven automatic switching.

The user has accepted each item through the interview answers. Confirmation of this combined
understanding is still required before implementation under the invoked grilling workflow.

## Facts to establish without asking the user

The earlier code inspection found four instrument candidate paths and no vocal-transcription path.
Existing score rendering lacks TAB and effect-cue output and is not musical validation.
Check actual capabilities before choosing implementations.

Read-only cost inspection found that the legacy `$5` setting covers estimated OpenAI token and
search costs within one run (`config.json:18`, `music_copy.py:172-184,194-195,230-255`).
It does not aggregate reruns or rehearsal revisions, and does not cover MVSep credits.
MVSep submission has no numerical spending-cap check (`musiccopy/separation/mvsep_batch.py`).
An OpenAI budget of zero blocks those model requests; it does not create a complete local workflow.
Direct local separation, feature extraction, and note-estimation workers exist, while five-part
arrangement and reviewed notation still require implementation work.
No old price or credit estimate is treated as a current quote or authorised spending.
