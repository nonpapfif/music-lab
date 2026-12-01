# Arrangement and rehearsal rendering

Call `arrangement.engine.render_arrangement(source, profile, output)` with source evidence, a roster
and a dedicated output directory. The returned review preserves the original input, realized pitches,
individual decisions, allocation method and guide paths.

## Boundaries

- `arrangement.domain` validates the JSON contract and creates immutable performer and instrument
  setup records. The source, equipment profile and realized performance remain distinct.
- `arrangement.playability` checks range, skill, string/fret reach and hand spans. With
  simplification enabled, it may shift pitches by octaves, reduce chords or remove secondary
  attacks. Held pitches retain their string or hand where possible. Every forced reattack appears
  in the change log.
- `arrangement.allocation` selects at most one phrase per physical instrument player per bar. A
  declared backing singer receives an additional monophonic vocal staff. The performer must have
  `can_sing_backing`, `backing_range` and `backing_level` configured. Vocal independence does not
  grant an additional instrumental part. A lone drummer can combine separately identified
  kit and percussion material in one bar. Each source keeps its own ledger row. The physical
  part counts one attack for a shared pitch and respects hand, pedal and polyphony limits.
  Multiple profiled drummers retain independent parts.
- For fixed instruments the dynamic program optimizes each independent bar. It uses the previous
  owner as a continuity preference. For multi-instrument performers `arrangement.song_schedule`
  uses HiGHS binary optimization across the entire passage. Each solve fixes the preceding optimum before
  maximizing the next objective: required count, lead vocal on a vocal setup, sum of 1 + importance,
  realization quality, then adjacent role continuity and primary instrument preference.
  Instrument changes consume the configured idle bars. A shared device can serve one player per
  bar. An unsuccessful solve fails the export. There is no wall-clock cutoff.
- `arrangement.score.clock` maps actual cell boundaries to elapsed time. It accepts recorded beat
  positions when cell boundaries are absent and uniform bars for handwritten examples. The final
  partial bar retains only recorded cells. `arrangement.score.performance` joins continuation
  marks into note intervals shared by notation and playback.
- `arrangement.score.notation` outputs staff MusicXML and uses Verovio to engrave bounded systems
  on A4 pages. `arrangement.score.tablature` exports individual string/fret parts for guitar and
  bass. String tuning is standard six-string guitar or four-string bass. Keyboard parts use two staves. Full-score review marks
  refer to detailed decisions in the review. Individual parts only flag the player's own material.
- `arrangement.score.playback` exports General MIDI and dry synthesized audio. It renders each
  physical performer once and combines those aligned signals at one gain into the full guide, individual guides and
  mix-minus FLACs. A singing instrumentalist's practice files combine both their parts. The
  sixteenth pitched MIDI channel uses a second port.
- `arrangement.score.export` coordinates adapters and attaches the artifact name to rendering failures.
  `arrangement.score.live_effects` builds the measured cues shared by `cues.md` and the optional
  `guide-effects.wav`. Declared delay, amplitude modulation and reverb capabilities can audition
  local tap delay, tremolo and decaying reflections on their assigned parts. Processing ends at
  each bypass or setup/parameter change. The mix uses the dry gain with a 97% amplitude ceiling.
  The augmented mix approximates live effects. Original hardware settings remain unknown.

## Limits and checks

The allocator optimizes the validated candidates. Fingering is a per-shape approximation and
the musical suitability of an inferred source, fingering or effect cue requires listening and
playing. One instrument part occupies the bar even during internal rests. The model does not
simulate breathing, pedal routing, vocal lyrics, string bends, exact patch loads or a performer's
movement between instruments. The tempo map assumes a quarter-note beat. Guide timbres are
generated locally and do not reproduce the original instruments.

Run `python -m pytest tests/test_rearrange.py tests/test_performance.py`. The tests cover
required-phrase priority, whole-song switch preparation, shared equipment, hand/string shapes,
ties, clipping of partial bars, MIDI ports, varying bar times, rendered PDF ink and page counts,
TAB pitches, independent vocal parts and sample-aligned mix-minus files.

## Source fidelity and rehearsal markings

A flexible player keeps the rhythm of a vocal, hook or drum phrase. Intermediate and advanced
bass players also keep bass attacks. When a double stop is physically impossible, the bass
retains its lower note. The review flags protected rhythms above the player's declared level.
A backing vocal from a named vocal source needs a vocal setup. The lead singer retains the lead
when both voices overlap. To sing a harmony at the same time, enable backing vocals on an
instrumentalist who can sing that line. The extra staff belongs to that musician. A single guitar source can supply two live guitar parts where a sustained voice and
independent attacks overlap at least twice, or where three distinct simultaneous dyads exhibit
repeated contrary motion or one voice moving against a repeated pitch. Only already-admitted notes are distributed, and
notes tied across a barline remain with their original performer. An idle, capable guitarist
must have an available setup. Both ledger rows retain the source phrase ID and identify their
live voicing. Numbered or separately supplied guitar parts retain their independent identities. Parts borrowed from another source identify it on the score.
Cells explicitly at rest across the instrument's sources are protected. A quiet piano stem
alone does not rule out playing a residual strings or synth part on keys.

Run `uv run --locked python rearrange.py examples/passage.json profiles/six-two-guitars.json out/example`
to export the score, individual parts and `cues.md`. The cue sheet identifies each assigned
player's phrase fermatas and lists ensemble holds once.

The CLI source JSON accepts the following optional score information. Bar numbers start at 1.
Grid steps start at 0, including within a pickup.

```json
{
  "key": "Bb minor",
  "chords": [{"bar": 1, "step": 0, "symbol": "Bbm"}, {"bar": 2, "step": 2, "symbol": "F/C"}],
  "roadmap": [{"bar": 9, "label": "A / first ending"}, {"bar": 17, "label": "A / second ending"}],
  "fermatas": [{"bar": 18, "step": 15}]
}
```

Supplied chords take precedence across their bar. The score uses slash basses and supports
power chords and omitted thirds (for example, `F(no3)`). Other chord spellings appear as
written text. All acoustic harmony prints as an estimate. The analyzer pools stem pitch classes by sounding
duration and relative level. It compares major/minor triads over bars and shorter spans where
both the instruments and the bass support changes. A root and third in a bass riff can imply a
chord. Sustained mix-supported bass pitches can suggest an inversion. A bass anticipation moves
the candidate to the previous bar only in the absence of conflicting upper voices. Uncertain
inversions and ambiguous triads remain unresolved. The score first uses these ensemble
candidates, then unambiguous per-stem triads lasting a beat in otherwise unresolved bars.
Regional key estimates use chroma and harmonic function in four to eight bars within the same
section. The score labels the start and end of supported regions. When there are no supported
regions, it can show the global key estimate. A unique rehearsal number identifies
each section occurrence. Roadmap labels preserve the supplied repeat, ending, jump or coda
location on the unfolded playback timeline. They do not cause a second traversal.

An individual phrase can supply a `lyrics` array with one syllable at each vocal attack and
`null` elsewhere. Its `fermatas` array lists grid steps, and its `effects` list can name written
pedal cues. A fermata marks the written hold without changing the recorded timeline. Measured
effect candidates remain labeled as possible effects. Audio-only input does not establish
lyrics, original repeat instructions, a fermata or a named pedal. The staff and string parts
include the available cues.
