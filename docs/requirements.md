# Five-person song reproduction

Status: requirements baseline for the redesign. The existing runtime does not yet implement
the complete workflow below.

## Product goal

When the user asks to analyse a song, produce the part scores, playable arrangement, and
section-specific sound and effect guidance needed for five people to reproduce it as closely
as practical.

The performers are one guitarist, one keyboard player, one bassist, one drummer, and one vocalist.
Scores, arrangement, and effects are included in the default request. They are no longer optional
follow-up stages for this target workflow.

This baseline supersedes the older six-person lineup, the omission of the vocal score, and the
separation-only default in the existing project references. Those references describe the legacy
workflow until the implementation and its skill instructions are updated.

## Delivery priorities

Build the musical capabilities in this order, after establishing the shared recording and timeline:

1. Guitar and keyboard scores, playable layer assignments, and their sound guidance.
2. Section-specific vocal effect guidance for Mantra.
3. Bass score and sound guidance.
4. Vocal melody, rhythm, and phrasing score.
5. Drums, deferred from the initial implementation.

Use bass evidence while arranging the keyboard, even before the bass score is ready. Vocal
effect guidance can use the recording, vocal stem, and timeline before vocal notation exists.
These delivery priorities do not change the musical priorities used to reduce layers.

The first implementation defers drum transcription, notation, practice guides, and drum-specific
verification. Keep the shared beat and measure checks for the other parts. The full product still
targets five performers; report a four-part delivery with its actual scope.

## Confirmed requirements

### Shared reference and timeline

- Use one selected recording version throughout analysis, separation, arrangement, and review.
- Preserve a recording link or file supplied by the user. When only a song name is supplied,
  prefer an official studio recording and ask when artist or version selection is materially
  ambiguous. Do not silently switch a supplied reference to a different version.
- Identify its musical sections and establish a shared time and measure reference for all parts.
- Retain uncertainty about tempo, meter, boundaries, or layer identity until evidence resolves it.
- Keep recording layers separate from performance parts. Brass or strings in the recording do not
  imply additional performers in the arrangement.

### Five performance parts

The default scores are arranged performance parts for these five people. A reference transcription
of the original recording's layers is an additional deliverable only when requested. Record the
differences between the arrangement and the recording.

| Performer | Required part score and guidance |
| --- | --- |
| Guitar | Notes and rhythm, usable fingering or TAB where appropriate, technique, and sound/effect cues. |
| Keyboard | Notes and rhythm for both hands, sound patches, voice allocation, and playable sound changes. |
| Bass | Notes and rhythm, fingering or TAB where useful, articulation, and sound/effect cues. |
| Drums | Drum notation, groove, fills, dynamics, and any sound or processing cues needed. |
| Vocals | Melody and rhythm, entrances, phrasing, supported breath marks, and vocal effect cues. |

Every part must use the same section names, measure references, and recording offsets.
Uncertain passages must be visible in the part score and review notes.

### Performance economy

Performance economy is a primary score-generation criterion, not just a final range check.
Preserve the essential musical role while choosing economical fingerings and voicings across
the passage, including transitions. Do not remove essential melody or chord colour merely to
reduce the written note count.

Guitar:

- When the same pitch can be played in several places, prefer the string/fret choice that reduces
  hand travel across the phrase. Judge adjacent notes and chord changes together.
- Use familiar, commonly played chord shapes as the starting point, including major, minor,
  seventh, and add9 families. Compare suitable positions and inversions while preserving the
  required harmony and important melody notes.
- For one chord grip, the highest minus lowest pressed fret must be less than three. Open strings
  do not contribute to that fret span. A fret-number difference of three or more is invalid.
- Check actual fingers, barre feasibility, string collisions, and the movement into the next grip.
  Familiar shape names alone do not prove that the fingering is feasible.

Tuning for guitar and bass:

- Prefer standard tuning for the performance part. Try a playable fingering, an octave
  substitution, or a reassignment that keeps the essential riff, harmony, or bass role. Record any
  substitution and preserve the song's key.
- Report the documented original tuning separately from the tuning required to play the
  arrangement. A low note candidate alone does not establish the original tuning or justify
  retuning.
- When Drop D or another down-tuning is needed to retain essential material, identify the
  affected part and passage, the exact strings and target pitches, and the musical reason.
  Identify a standard-tuning alternative and its compromise when one is playable. Put a verified
  required retuning at the start of the part as well as in the arrangement notes.

Keyboard:

- Leave the bass part's low-register role and bass-line movement to the bassist. Avoid doubling
  that line at unison or in octaves and avoid competing with its register.
- Choose supporting harmony and other assigned roles in suitable registers. This is not a blanket
  ban on every shared pitch class in higher-register harmony.
- Prefer a playable one-hand solution. Use both hands only when essential assigned material
  cannot reasonably be handled by one hand; state why both are needed.
- Prefer one to three simultaneous notes per hand. Four-note hand shapes are an exception to
  minimise and review, not a routine target. Five or more simultaneous notes in one hand are invalid.
- A hand's simultaneous highest-to-lowest interval must not exceed one octave, or 12 semitones.
  Ninth-or-wider hand spans are not allowed. Keep voicings compact and minimise unnecessary jumps.
- Check held notes across overlapping events, not just notes sharing an onset. Do not assume
  unverified pedal, latch, or arpeggiator behaviour makes an otherwise invalid hand shape playable.
- Use two aligned keyboard staves with the right hand above and the left hand below. Keep that
  order and hand assignment throughout; show rests on an unused hand's staff. Do not merge both
  hands onto one staff or choose staff order from note pitch alone.

### Reassigning additional layers

- Analyse brass, strings, synths, extra guitars, and other relevant recording layers.
- Assign their essential musical functions to the five performers using playable substitutions,
  sound patches, and effects as appropriate.
- Prioritise the song's recognisable melodies, riffs, groove, harmony, and characteristic entrances.
- When simultaneous layers exceed the five performers' capacity, preserve characteristic
  melody/riffs and groove first, then essential harmony, then background pads and decoration.
  Keep the reduction decisions visible.
- Check simultaneous playing. Stacking sounds does not by itself make independent piano, brass,
  and string parts playable by one keyboard player.
- Check available hands, playing ranges, instrument changes, polyphony, and time for sound changes.
- Explain material substitutions, simplifications, and omissions compared with the recording.
- Keep the recording's key in the first version. Transposition is deferred as a possible future
  feature; flag range conflicts without silently changing the performance key.

### Sound and effect guidance

For each relevant passage and performance part, state:

1. The section and recording time, plus measure references once verified.
2. The musical role and recording layers being reproduced.
3. The instrument sound or sound patch required.
4. The playing technique and effect type, including a dry or no-change indication where useful.
5. The effect's musical purpose and when to enable, disable, or change it.
6. The transition to the next passage and the practical switching action.
7. What was observed in the recording and what is a reproduction choice.

Include vocal processing with the same attention as instrumental processing.
Distinguish sound patches from audio effects. Do not claim exact original studio settings.
Provide device-specific chains, starting settings, and passage-by-passage on/off or change cues.
These settings must fit confirmed equipment and be labelled as reproduction choices that need
listening checks. Loadable preset-file creation is outside the default deliverable scope.
Do not invent preset identifiers or assume switching automation exists.
Minimise sound changes and plan manual changes at playable moments. Consolidate sounds or adjust
assignments if a change would interrupt playing. MIDI-driven automatic switching is a later
optional extension, not part of the first version.

### Confirmed equipment

| Performance part | Equipment confirmed by the user |
| --- | --- |
| Guitar | Fender Miyavi Telecaster, Super-Vee Maverick 6-saddle bridge, Neural DSP Quad Cortex. |
| Keyboard | Arturia MiniFreak. |
| Bass | Kazuki Arai Bass. No dedicated effects processor confirmed. |
| Drums | Drums. Kit and trigger/sample equipment not specified. |
| Vocals | Neural DSP Mantra. Microphone, interface, computer routing, and switching not specified. |

Device capabilities checked against official documentation on 2026-11-04:

- MiniFreak is a six-voice polyphonic synthesizer. Plan sound roles within the selected patch
  and voice mode. Independent multi-part splits and unrestricted sound layering must not be
  assumed. The user's installed firmware and actual patches still need verification.
  [Arturia specifications](https://www.arturia.com/products/hardware-synths/minifreak/details).
- Mantra is computer software with standalone and plugin operation; it does not run as a
  Quad Cortex device plugin. Keep the vocal and guitar processing assignments distinct.
  [Mantra product information](https://neuraldsp.com/plugins/mantra).
- Mantra's Tracking mode is intended for live use. Its input mode affects feature availability:
  Tune, Harmonies, and Doubler are disabled for stereo input. Choose the vocal input mode and
  confirm the audio path before relying on those functions in a performance part.
  [Mantra manual](https://neuraldsp.com/manual/mantra).

These are documented capabilities, not a claim that the user's live rig has been tested.

### Review and delivery

- Deliver five performance parts, an arrangement overview, and sound/effect guidance.
- First assemble a full-song performance draft automatically, with all five parts as the target.
  Keep unsupported or uncertain passages explicit; a missing part is not a completed part.
- Revise the draft using the user's listening and rehearsal feedback, retaining the reviewed scope.
- Accept correction requests by performance part, measure or recording time, and the issue.
  Update the affected passages and linked score, effect, and guide artifacts together. Reuse
  unaffected verified work; a shared-timeline change can affect more than one part.
- Deliver PDF and editable MusicXML scores by default. Include TAB alongside guitar and bass
  notation; use drum notation for drums and melody/rhythm/phrasing notation for vocals.
- Include a synthetic practice-guide MP3 for each performance part to check notes and rhythm.
  Identify unresolved passages; these guides do not claim the recording's original instrument tone.
- Report missing parts and unresolved passages. Do not replace uncertain material silently with
  rests or claim full completion because files were generated.
- Keep technical validation separate from musical review and actual rehearsal validation.
- Identify which parts and passages have been compared with the recording.
- Connect each recording layer to its assigned performer, part score, and sound/effect cues.
- Preserve useful partial results when another part fails.

### External processing and cost

- Minimise separately billed external processing across separation, transcription, and model APIs.
- The default per-song separately billed external-processing cap is zero. The user strongly
  prefers local processing for routine work. Reuse verified work and run local tools first.
- Do not automatically submit separately billed OpenAI, MVSep, or other service jobs. If local work
  leaves a useful target unresolved, report the issue and any scoped paid option without submitting
  it. A later explicit budget change can authorise work within that revised cap.
- Keep useful local results and identify unresolved scope rather than silently exceeding the cap.
- Do not treat the legacy CLI's model budget as the redesign's policy or as coverage of all services.
- Zero additional processing spend does not require offline source discovery. Recording lookup
  and acquisition still follow the existing authorised source/version workflow.

## Existing operating constraints to carry forward

- Reuse verified inputs and results before creating new ones.
- Use local separation first; external API work stays within the authorised scope.
- Keep code, environments and model installations under the project directory. Store new
  audio, run state and delivery artifacts on the configured mounted external volume.
- Keep credentials outside the project in the central secret store.
- Keep standalone skill originals in the canonical iCloud directory and use directory symlinks.
- Preserve source audio, models, existing results, and provenance during the redesign.
- Carry forward the established live-performance constraint of no backing tracks.
  Record any later change explicitly; do not assume loopers, sequencers, or automated playback.
- Do not allocate the same physical processor to incompatible simultaneous uses.

## Completion criteria

A package has reached full-song completion only when:

- All five performers have usable part scores on the same musical timeline.
- Important additional layers have a playable assignment or a documented reduction decision.
- Simultaneous playing and sound changes have been checked against known performer and
  equipment constraints.
- Guitar grips and phrase transitions satisfy the fret-span and fingering rules. Keyboard
  voicings respect the bass role, one-hand preference, hand-note counts, and octave span.
- Keyboard PDF and MusicXML notation preserve right-hand-above-left-hand staff order.
- Vocal and instrumental effect cues identify the passage, purpose, and required changes.
- Required parts and important passages have musical review coverage, with remaining uncertainty
  reported explicitly.

An unresolved required part, important unreviewed passage, or unverified playing constraint makes
the package partial. Deliver useful partial work with a clear account of the reviewed scope.
Technical artifact checks, musical review, and actual rehearsal results remain separate.

## Proposed structure for the next design discussion

```text
selected recording
  -> recording layers and shared musical timeline
  -> five-person arrangement
  -> five part scores and sound/effect cues
  -> reference comparison and playability review
  -> delivery with review coverage
```

Separation and automatic note estimation support this workflow. They are intermediate tools,
not completion criteria.

Each module should expose a small interface around its confirmed responsibility. The arrangement
connects layer analysis, part scores, and effect cues so those decisions do not drift apart.
This is a responsibility map, not a selected package layout, class hierarchy, or implementation plan.

## Per-recording facts and implementation verification

- Installed MiniFreak firmware, available patches, and practical sound-change controls.
- Mantra's live computer/interface path and how effect changes will be operated.
- Bass/drum processing resources, if a particular arrangement requires them.
- Available listening and rehearsal evidence, labelled by the parts and passages actually reviewed.
- Local transcription and rendering capabilities for the confirmed score and guide formats.

These are facts or implementation checks to resolve when needed, not silently assumed product
decisions. The design interview's twelve policy questions are answered; overall confirmation of
the shared understanding remains pending in [the interview record](design-interview.md).

## Deferred features

- Shared transposition of the five-part arrangement. The first version preserves the recording's key.
- Loadable device-preset files and MIDI-driven automatic sound switching.

## Existing runtime backlog

The audit at `runs/audit-2026-11-04/report_ko.txt` identified seven reproduced problems:
input identity across API fallback/resume, continued requests after authentication failure,
successful local targets repeated in fallback, silent API outputs accepted, incomplete validation
of existing API files, stale delivery links after re-export, and non-MP3 content in MP3-only ZIPs.

These cases are covered by the framework regression suite. Their fixes bind input and output
identity, preserve partial results, enforce explicit external authorization, and restrict delivery
to the current selected artifacts. Musical review remains scoped to independent evidence.
