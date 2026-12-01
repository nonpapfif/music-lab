# Music Copy Lab

A recorded song is turned into a playable arrangement for five performers:
guitar, keyboard, bass, drums, and vocals.

## Language

**Recording**:
The specific recorded version of a song selected as the reference for a copy.
_Avoid_: Song, source track

**Recording Layer**:
A distinct musical sound in the recording, such as a guitar riff, brass phrase, or string pad.
Its identity and presence can be confirmed, probable, or unresolved.
_Avoid_: Band part, player, stem

**Stem**:
An extracted audio estimate used to inspect or practise one or more recording layers.
A stem is not proof that a layer was independently recorded or accurately recovered.
_Avoid_: Original multitrack, isolated original

**Performer**:
One of the five people playing guitar, keyboard, bass, drums, or vocals.
_Avoid_: Recording layer, session

**Performance Part**:
The music and sound changes assigned to one performer throughout the arrangement.
One performance part can reproduce several recording layers within that person's playing limits.
_Avoid_: Stem, recording layer

**Arrangement**:
The playable distribution of recording layers among the five performance parts.
It identifies what is retained, reassigned, substituted, simplified, or omitted.
_Avoid_: Original transcription, separation

**Performance Economy**:
Low physical effort and hand movement when choosing among musically appropriate ways to play a
passage, including the transitions between notes and chords.
_Avoid_: Fewest written notes, lowest fret number

**Chord Shape**:
The strings, frets, and finger placement used to play a guitar chord voicing.
It is distinct from the chord's harmonic name.
_Avoid_: Chord symbol, arbitrary pitch collection

**Layer Reduction**:
A documented reassignment, combination, simplification, or omission of recording-layer material
needed to make the five-person arrangement playable.
_Avoid_: Separation failure, missing transcription

**Performance Key**:
The tonal key used by all five performance parts for the same arrangement.
_Avoid_: Sound patch, guitar tuning

**Part Score**:
The notation for one performance part of the five-person arrangement on its shared timeline.
It includes the playing instructions and cues needed to perform that part.
_Avoid_: Raw note candidates, stem

**Reference Transcription**:
Notation of the selected recording's musical material before five-person performance adaptation.
It is distinct from the arranged part scores delivered by default.
_Avoid_: Arrangement, part score

**Performance Draft**:
A provisional five-person arrangement with part scores, sound guidance, and explicit unresolved
passages, available for review and rehearsal feedback.
_Avoid_: Reviewed copy, verified full-song score

**Practice Guide**:
A synthetic audio rendering of a performance part for checking and practising its notes and rhythm.
It is distinct from the recording, an extracted stem, and the final performance tone.
_Avoid_: Original stem, tone reference

**Correction Request**:
A reported issue tied to a performance part and a measure or recording-time passage.
It identifies the material that needs review within an existing arrangement.
_Avoid_: New recording, new arrangement

**Sound Patch**:
The instrument sound selected to reproduce a musical role, such as piano, brass, or strings.
A sound patch is distinct from an effect applied to that sound.
_Avoid_: Effect, preset number

**Sound Setup**:
A proposed device-specific sound or processing chain and starting settings for a performance role.
It is distinct from a loadable preset file and from verified original production settings.
_Avoid_: Original preset, effect cue

**Effect Cue**:
A timed instruction to enable, disable, or change processing on a performance part,
including vocals, with its purpose and transition stated.
_Avoid_: Sound patch, original studio settings

**Reference Observation**:
An evidenced statement about the selected recording, separate from a proposed way to recreate it.
_Avoid_: Arrangement choice, confirmed original effect chain

**Reproduction Choice**:
A proposed performance, sound patch, or effect decision for the five-person arrangement.
It can approximate the recording without claiming to recover the original production settings.
_Avoid_: Reference observation, original studio settings

**Technical Validation**:
Checks that an artifact can be decoded, opened, rendered, or structurally inspected as intended.
_Avoid_: Listening review, musical accuracy

**Musical Review**:
Comparison with the recording to assess notes, rhythm, layer coverage, sound, and playability.
It applies only to the parts and passages that were actually reviewed.
_Avoid_: File generated, technical validation

## PDF score analysis

**Source score**

The PDF the user supplied as evidence for written notes and notation.

**Recognition draft**

The initial MusicXML produced by optical music recognition.

**Restored score**

A score checked against the source, with corrections and unresolved findings
linked to their printed measures.

**Complete review**

Every requested part and measure has been compared with the source.
MIDI delivery also requires checking playback order across repeats and jumps.

**Partial delivery**

The reviewed scope and unresolved items identify the affected measures and artifacts.
