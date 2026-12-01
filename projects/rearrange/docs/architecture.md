# Five-person workflow design

Status: proposed architecture based on the confirmed [requirements](requirements.md).
No runtime modules or artifact schemas have been migrated by this document.
Use the terms in [GLOSSARY.md](../GLOSSARY.md).

## Shared arrangement

The central output is one arrangement for five performers. Part scores and sound/effect cues
must be produced from that same arrangement revision. Neither output independently decides
who plays a recording layer.

```text
song request and selected recording
                 |
        recording analysis
        layers + musical timeline
                 |
         selected separation
                 |
          note estimation
          candidate events with evidence
                 |
         five-person arrangement
         assignments + reductions + sound/effect cues
                 |
          five part scores + practice guides
                 |
       musical and playability review
                 |
           scoped delivery
```

Separation can be skipped for passages with sufficient existing evidence. Failures are attached
to the affected layer or part so independent work can continue. A missing recording, unverified
timeline, or account-wide failure must not be hidden by continuing as though the input existed.

## Module responsibilities and interfaces

These are proposed responsibility seams, not implemented functions or a required class hierarchy.
Keep existing worker scripts where they already provide useful local or external execution.
The first-version execution path must respect zero separately billed external-processing spend.
Existing local workers are reusable; the legacy top-level CLI's mandatory model calls and automatic
API fallback are not the new default. Do not implement local-only operation merely by setting
that CLI's model budget to zero.

| Module | What the caller provides | What the caller receives | Responsibility kept inside |
| --- | --- | --- | --- |
| Recording | Song request, recording selection, available evidence. | Recording identity, layer map, timeline, sound observations, and unresolved items. | Source/version checks, offsets, evidence provenance, and musical grid uncertainty. |
| Separation | Recording identity and selected layer targets. | Validated stem references and target-specific outcomes. | Verified reuse, local execution, authorised API fallback, saved remote jobs, and audio validation. |
| Transcription | Recording or stem evidence, selected layers, and shared timeline. | Note/rhythm candidates with their evidence and unresolved scope. | Available model execution, instrument support checks, timing alignment, and candidate provenance. |
| Arrangement | Layer/timeline evidence, note estimates, five-performer profile. | One arrangement revision with assignments, reductions, playable events, and sound/effect cues. | Performance economy, bass/keyboard role checks, simultaneous playing, hand/range limits, sound substitutions, and transitions. |
| Score | One arrangement revision. | Five part scores with matching cue references. | Part notation, guitar/bass TAB, right-hand-above-left-hand keyboard staves, rendering, shared measure labels, and artifact checks. |
| Review and delivery | Recording, arrangement, part scores, and scoped review evidence. | Review coverage, unresolved items, and deliverable artifact references. | Musical comparison, playability findings, completion assessment, and selected-file packaging. |

A small workflow coordinator schedules these modules and persists progress. It must not duplicate
their target selection, reuse decisions, or completion rules. A model response is a proposal until
its evidence and artifact requirements have been checked.

## Records that connect the work

| Record | Relationships and invariant |
| --- | --- |
| Recording identity | Selected version, source audio hash, music offset, and gain identify the exact reference. |
| Timeline | Sections, recording times, meter/tempo information, and measure references share one revision. Unverified grid entries stay visible. |
| Recording layer | Stable layer identity, evidence, presence, regions, and extraction limitations stay separate from performer assignment. |
| Stem result | Identifies the recording/input hash, requested layer targets, model/settings, artifact hashes, and review state. |
| Note estimate | References the recording or stem, layer, timeline, estimator, and passage. Candidate notes stay distinct from reviewed performance events. |
| Arrangement | References the recording, timeline revision, and layer-map revision. Every important layer has an assignment or a reduction decision. |
| Performance part | Belongs to one of guitar, keyboard, bass, drums, or vocals. Carries the playable events and references the arrangement's sound/effect cues. |
| Sound/effect cue | Identifies the performer, passage, purpose, patch/processing choice, and practical change action. States observation versus reproduction choice. |
| Review | Identifies the exact recording, artifact/arrangement revision, part, passage, method, and finding. File validity and musical findings remain separate. |
| Correction request | Identifies the part, measure or recording-time passage, and reported issue in the arrangement under review. |

Reuse is conditional on these relationships, not merely on a completed flag or matching filename.
Changing the reference or an arrangement decision invalidates affected downstream work. It must
not silently relabel old stems, scores, or effect cues as results for the new reference.

The existing JSON artifacts remain useful migration inputs. Schema changes require explicit
implementation work; this proposal does not reinterpret or overwrite saved legacy API state.
Preserve a supplied reference link/file. For a song-name-only request, prefer an official studio
recording and resolve material artist/version ambiguity before downstream work.

## Arrangement rules

For each passage:

1. Identify which recording layers carry the melody, groove, harmony, and characteristic texture.
2. Compare the required simultaneous musical events across all five performers.
3. Assign each essential role to a performer and choose an available sound patch or effect.
4. Check ranges, hands, voice use, articulation, and switching actions.
5. Reassign, combine, simplify, or omit a role that cannot be played. Record the reason and result.
6. Produce the part events and cues together, then review the next passage's transition.

Where reduction is needed, retain characteristic melody/riffs and groove, then essential harmony,
then background pads and decoration. Use manual sound changes at playable moments and consolidate
sounds or assignments where a change would interrupt playing. Keep the recording's key in the
first version; transposition and MIDI-driven automatic switching are deferred features.

### Economical fingerings and voicings

Choose fingerings and voicings while constructing the arrangement, rather than treating them as
formatting to add after transcription. Compare musically appropriate alternatives across phrases.

- Guitar feasibility includes a pressed-fret span below three, valid string/fret pitches, actual
  finger use, and barre feasibility. Prefer familiar chord shapes and less hand travel between
  adjacent events instead of choosing each grip independently.
- Keyboard feasibility includes no more than four simultaneous notes per hand and a span no wider
  than an octave. Prefer one to three notes; treat four as costly. Prefer one-hand playing and
  justify both-hand passages only where the essential material requires them.
- Evaluate keyboard and bass assignments together. Avoid taking the bassist's low-register role
  or duplicating the bass line, without deleting all matching pitch classes from upper harmony.
- Assess overlapping held notes and transitions. Do not equate one event with one complete hand
  requirement or use unverified pedal behaviour to bypass a hand constraint.
- Render keyboard hands as two aligned staves: right above, left below, with rests for unused hands.
  Preserve the chosen hand assignment rather than inferring hands or staff order from pitch.

Invalid spans and hand-note counts are feasibility failures. Hand travel, common chord shapes,
compact voicings, and avoiding unnecessary two-hand playing guide the choice among feasible
arrangements. Keep important musical content or document a reduction when no valid option exists.

For example, a keyboard player required to play independent piano, brass, and string lines is a
conflict to resolve. Naming a combined patch is not sufficient evidence of playability.
MiniFreak capability checks must use the actual patch and voice mode, not a generic workstation's
split/layer assumptions. Do not add a hidden sixth player or a backing track to resolve a conflict.

Vocal harmonies generated by Mantra are reproduction choices. Their pitches, musical purpose,
input mode, and practical control must be checked; they are not additional human vocalists or
evidence that the original backing-vocal tracks were recovered.

## Score and effect delivery

Each part score shows its entrances, rhythms, notes, necessary technique, and sound/effect changes
on the shared timeline. Effect instructions identify where a change starts and ends, its purpose,
and who or what performs the switch. Actual controller support remains a prerequisite for any
automated switching proposal.

Confirmed deliverables are PDF and editable MusicXML part scores, accompanied by an arrangement
table and effect guide. Guitar and bass scores include TAB. Device-specific chains and starting
settings belong in the effect guide; loadable preset-file creation is outside the default scope.
Each part also receives a synthetic practice-guide MP3 for checking notes and rhythm. It shares
the part score's arrangement revision and unresolved passages, without claiming the original tone.
Keep MP3-only audio archives separate from score/document archives so the existing stem-delivery
rule remains clear.

## Validation and completion

The [automatic verification plan](automatic-verification.md) defines the proposed review interface,
independent evidence checks, known-answer tests, and model adoption gates. It reuses installed
models before adding weights and keeps development supervision separate from per-song correction.

| Check | Evidence it provides | What it does not prove |
| --- | --- | --- |
| Audio validation | Decodable, dimensionally consistent, finite, non-silent output with known provenance. | Correct separation or instrument identity. |
| Score validation | Renderable notation, shared references, ranges, timing consistency, and valid cue links. | Correct notes and musical phrasing. |
| Playability review | Assessed simultaneous events and sound changes against known performer/equipment limits. | A successful rehearsal. |
| Automated musical comparison | Scoped pitch, timing, and retained-role evidence with unresolved findings. | Human listening, exact original tone, or accuracy outside measured coverage. |
| Musical review | Compared specified parts/passages with the recording and identified losses or uncertainty. | Accuracy in unreviewed passages. |
| Rehearsal feedback | Actual performers' findings about a specified arrangement revision. | Automatic correctness of another revision. |

Automated note candidates and rendered PDFs are useful drafts. Full-song completion requires the
review coverage and playable assignments defined in the requirements. Missing vocal transcription,
unreviewed passages, or unknown switching constraints must keep the affected scope partial.
The agreed first-delivery workflow is an automatically assembled full-song performance draft,
followed by corrections from listening and rehearsal feedback. Reference transcriptions are
additional requested work, not a second mandatory score set for every song.
Correction requests identify the part, measure or recording time, and issue. Update affected
passages and linked scores, guides, and effect cues together while retaining unaffected verified
work. Timeline or arrangement changes must invalidate all affected review scope, even across parts.

## Current implementation and gaps

- The default CLI is local and uses a zero external-processing budget. It binds prepared audio,
  separation results, score revisions, and selected delivery files to their inputs. Run artifacts
  default to the configured external volume. Explicit paid processing uses separate authorization.
- Local note candidates feed a shared-tempo performance draft. The reduction records omissions
  and tuning limitations. Instrument identity, meter, essential-role retention, patch choices,
  and acoustic similarity still need independent musical evidence.
- The score exporter preserves section offsets and silence across MusicXML, PDF, and guides.
  The score manifest selects the current revision's sections and required output formats.
  Guitar and bass retain their standard-tuning TAB assignments. Keyboard hands keep two staves.
- The supervisor binds source, candidate, input, evaluator, and output evidence. Candidate
  execution is isolated from references. Development cycles use calibration evidence and a
  frozen candidate receives a final held-out evaluation.
- Vocal notation and drum deliverables are not yet supported by the local production path.
  The runtime profile uses five performers. Older linked six-person references describe the
  legacy workflow and are superseded by the current versioned runtime profile.
- Fully verified layer allocation, phrase roles, device-specific sound choices, and rehearsal
  validation remain product work. A technical pass retains its measured scope.

## Implementation order

1. Establish recording identity, shared timing, and target-specific outcomes. Maintain the audit regression checks at the reused execution paths.
   Keep separately billed external calls disabled by default across every stage, not only the
   legacy OpenAI ledger, and preserve useful partial local work.
2. Define and validate one five-part arrangement record linking layer assignments, playable events,
   and sound/effect cues. Keep unverified material explicit.
3. Follow the [delivery priorities](requirements.md#delivery-priorities). Connect note estimation
   and review for guitar and keyboard first. Use bass evidence for register and role checks while
   the bass score is deferred. Validate known-answer tests and short representative passages
   before making full-song accuracy claims or adding a model.
4. Generate each in-scope part score and effect guide from the same arrangement revision. Support
   vocal effects before vocal notation. Check renderability, musical alignment, and equipment
   constraints. Keep drum deliverables outside the initial scope.
5. Integrate review coverage and rehearsal feedback, then migrate the entry workflow and canonical
   skill instructions. Preserve existing artifacts and remote job identities.

No additional transcription model, dependency, device preset format, or controller implementation
is selected by this proposal. Those decisions require capability evidence for the relevant step.
