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
- The five-piece `band-live` profile opts into `cover_non_band`. It reserves the existing
  core band assignments first and considers the additional source lines afterward.
  `arrangement.nonband_cover` classifies pitched evidence as lead, counter-melody, riff,
  rhythmic stab, sustain or harmony. It admits complete note spans (octave reductions
  allowed), prioritizing the upper line, musical importance and source note coverage.
  It can add a line to a busy piano or guitar without removing or moving existing notes.
  The combined physical shape must fit two hands or the guitar's six strings, declared model
  fret reach (21 for the Miyavi Telecaster, 24 for generic guitars) and four fretting fingers.
  A barre cannot cross a played string at a lower fret. The named Miyavi Telecaster's constraints
  also apply to core guitar parts without non-band coverage, including legacy saved profiles.
  Its effective pitch ceiling is MIDI 85 even if an older profile declares a higher range.
  Players with several guitars use the selected setup's own limit, even when their equipment
  names are equal or omitted. A shared layer cannot occupy another of the player's setups.
  A core guitar chord outside the applicable limits is revoiced, or reduced only when
  simplification is declared and no legal fingering exists; the source ledger and explicit
  change mark remain. The keyboard register, polyphony, per-bar attack density, idle-bar switches and equipment
  limits still apply. A declared MiniFreak (either `MiniFreak` or `Arturia MiniFreak` in model or equipment,
  case-insensitive) requires every sounding pitch set, including holds and shared layers,
  to lie inside its declared register and one 37-key C-to-C octave position. In MIDI terms,
  `max(pitches) <= 12 * (min(pitches) // 12) + 36`. A B2–B5 chord therefore does not fit
  even though its span is exactly 36 semitones. The range still permits whole-octave
  selection. This per-slice screen does not establish that octave changes between
  successive voicings are practical during a performance.
  Other keyboard setups retain their existing limits. A synth carries one suggested sound type,
  not an assumed split/layer.
  This is a two-stage heuristic, not a proof of globally optimal non-band coverage.
  Individual source ledgers remain intact; `shared_cover` links participating phrase IDs and
  the anchor's `cover_performance` holds the single combined physical part.
- Only a profile with the explicit boolean `"share_keyboard_layers": true` enables the
  experimental keyboard-layer policy (absent or false preserves the master allocation).
  Keyboard and synth aliases (keyboard, keyboards, electric-piano, digital-piano, organ,
  harpsichord, piano, synthesizer, synthesiser, synth-lead, synth-pad) are core sources with
  their native fit and rest protection; they never receive cover fields.
  `arrangement.keyboard_layers` lets simultaneous core keys, synth and guitar parts share one
  playable staff. The whole-song schedule may count a second part only on a selected keyboard
  host candidate (a keys setup splits or layers; a synth patch layers only synth sources).
  The layer candidates and final layer admission use the ordinary setup's realized
  pitches, attacks and holds, preserving protected rests and skill reductions.
  After non-band cover, a solo core keyboard part may be refitted by whole note spans
  when that keeps more source attacks without bypassing skill reductions or protected rests.
  Remaining core parts may join keys, synth or guitar staves. Physical hand, string, range,
  polyphony, attack-density, switch and equipment limits are unchanged.
  `shared_layers` links the phrase IDs and the anchor's `layer_performance` holds
  the combined part (non-band `cover_performance`, when present, holds the same staff).
  Layer candidates inform the optimizer, but the final cover/refit/layer passes are heuristic.
- In both policies:
  Bass, drums and the lead singer do not become extra melodic accompaniment players.
  A performer with a lead vocal setup is excluded from backing candidates, even when
  that backing phrase is required or the singer is otherwise idle. A separately declared
  backing-only singer can still sing a backing line. Borrowed instrumental material must
  match a declared setup role (role or base role) and a non-simplifying setup rejects
  phrases above its skill level. The live guitar profile explicitly includes the backing
  role for instrumental vocal harmonies.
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
playing. One instrument setup occupies the bar even during internal rests. The live coverage
profile may fill spare capacity on that setup; it does not assume independent tones
on a shared guitar or keyboard. Additional source effects on shared parts remain evidence
and are not independently auditioned. Undetected or unpitched loops/effects are unresolved,
not invented notes. Suggested synth patches and the provisional keyboard ranges require rehearsal
validation. Profiles without `cover_non_band` or the explicit sharing option retain
the original one-phrase allocation (except the existing single-drummer combination).
The model does not
simulate breathing, pedal routing, vocal lyrics, string bends, exact patch loads or a performer's
movement between instruments. The tempo map assumes a quarter-note beat. Guide timbres are
generated locally and do not reproduce the original instruments.

Run `python -m pytest tests/test_rearrange.py tests/test_performance.py`. The tests cover
required-phrase priority, whole-song switch preparation, shared equipment, hand/string shapes,
ties, clipping of partial bars, MIDI ports, varying bar times, rendered PDF ink and page counts,
TAB pitches, independent vocal parts and sample-aligned mix-minus files.

## Source fidelity and rehearsal markings

A flexible player keeps the rhythm of a vocal, hook or drum phrase. Intermediate and advanced
bass players also keep bass attacks. For an intermediate or advanced guitar setup, a measured
native guitar pulse retains its attacks when the attack density fits the player's level, even
if chord width, register motion or offbeat activity raises the overall difficulty estimate.
The chord, range and fingering constraints still apply. Edited phrases do not use the original
density evidence, and faster pulses and beginner setups keep the usual simplification.
For intermediate or advanced native keyboard material with measured playable attack density,
the higher-difficulty harmony reduction admits up to four pitches rather than forcing a dyad.
The setup's range, polyphony and hand-span checks still apply. Keys retain the measured rhythm;
synth material with a mean sounding span of at least one beat also retains its sustain attacks.
Higher-difficulty shorter synth figures keep the existing secondary-attack reduction. When
a keyboard chord must be reduced, retain distinct pitch classes, already sounding voices
and original-register pitches before sacrificing chord color. Prefer the upper voice and
omit a redundant fifth before a third where the source bass and third support that triad.
Before choosing an omission, check how many of the remaining pitches can fit the two
hands within the current polyphony limit. This avoids deleting the playable octave of a
duplicated chord tone and then having to remove more notes.
Faster or beginner phrases retain the usual sparse cap, and edited phrases cannot rely
on stale density evidence. This changes core voicing decisions, not the source grid, setup
ranges, required allocation priorities, or the opt-in coverage rules for additional layers.
Saved sessions open their existing artifacts unchanged. Re-rendering their saved source and
profile intentionally uses the current rhythm and physical fingering rules, even if the profile
does not opt into non-band coverage. An explicit eighth-note grid preserves that grid, not
previous arrangement decisions.
When a double stop is physically impossible, the bass
retains its lower note. When a bass part sounds, keys and synth cells drop notes below C3 that share its pitch class at the same step,
unless that would empty the cell or the note is held. The review flags protected rhythms above the player's declared level.
For the default profiles, a backing vocal from a named vocal source needs a vocal setup.
The live coverage profile can instead play an unsung backing harmony on an available instrument. The lead singer retains the lead
when both voices overlap. To sing a harmony at the same time, enable backing vocals on an
instrumentalist who can sing that line. The extra staff belongs to that musician. A single guitar source can supply two live guitar parts where a sustained voice and
independent attacks overlap at least twice, or where three distinct simultaneous dyads exhibit
repeated contrary motion or one voice moving against a repeated pitch. Only already-admitted notes are distributed, and
notes tied across a barline remain with their original performer. An idle, capable guitarist
must have an available setup. Both ledger rows retain the source phrase ID and identify their
live voicing. Numbered or separately supplied guitar parts retain their independent identities. Parts borrowed from another source identify it on the score.
Cells explicitly at rest across the instrument's sources are protected. A quiet piano stem
alone does not rule out playing a residual strings or synth part on keys. The live coverage
profile may intentionally borrow additional source material during an original guitar or piano
tacet without changing the core source's ledger. The score and `cues.md` identify each borrowed
line and suggested sound by section; omitted and unresolved sources remain visible.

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
The exported `chord-chart.md` uses exactly these score-facing events and tonal spellings,
with supplied, ensemble (including key respelling), or per-stem provenance. Its steps are
zero-based, while the machine cues use one-based steps. Other harmony analyses are separate
evidence, not events to substitute for the score.
Regional key estimates use chroma and harmonic function in four to eight bars within the same
section. The score uses regional estimates inside supported regions and the global estimate
outside them, emitting a key event only when the effective key changes. Without a global
estimate, the key remains uncertain outside those regions. A supplied key takes precedence
over every estimate. A unique rehearsal number identifies
each section occurrence. Roadmap labels preserve the supplied repeat, ending, jump or coda
location on the unfolded playback timeline. They do not cause a second traversal.

An individual phrase can supply a `lyrics` array with one syllable at each vocal attack and
`null` elsewhere. Its `fermatas` array lists grid steps, and its `effects` list can name written
pedal cues. A fermata marks the written hold without changing the recorded timeline. Measured
effect candidates remain labeled as possible effects. Audio-only input does not establish
lyrics, original repeat instructions, a fermata or a named pedal. The staff and string parts
include the available cues.

## Coverage evaluation

The reusable benchmark reads external Slakh2100 Redux MIDI files, using the release's
validation/test split and the first 12 complete 4/4 bars of eligible tracks. It measures
per-source pitch-class onsets and adjacent top-line attack coverage for non-band sources,
exact-pitch onsets for core sources, and validates the actual physical staves.
The 50 ms metric uses one-to-one matching with no offset criterion. The second metric
uses the quantized 16th-note grid. Compare with the same benchmark and profile against
the baseline checkout.

```sh
python -m research.arrangement_cover.evaluate /path/to/slakh2100_flac_redux \
  /path/to/results --split test --count 24
python -m research.arrangement_cover.evaluate_audio /path/to/source.json \
  profiles/band-live.json /path/to/audio-results.json --midi /path/to/all_src.mid
```

The audio evaluator separately reports analysis-source fidelity and pooled MIDI matches.
The metric records use distinct `families` and `sources` namespaces; aggregate `core` and
`nonband` counts remain separate, even if a real stem ID equals its family label.
The real residual stem does not identify independent ground-truth tracks, so its pooled
score is not proof that each source melody was recovered. Neither metric establishes
musical fidelity by ear.

**Correction (2026-12-04; [#38](../../docs/accuracy-claims-corrections.md#pr-38),
[#41](../../docs/accuracy-claims-corrections.md#pr-41),
[#46](../../docs/accuracy-claims-corrections.md#pr-46),
[#47](../../docs/accuracy-claims-corrections.md#pr-47),
[#48](../../docs/accuracy-claims-corrections.md#pr-48),
[#67](../../docs/accuracy-claims-corrections.md#pr-67)).** The 24-track non-band recall gain 37.67%
to 85.27% is near the metric ceiling of 87.22%.
The 1,188 unchanged core decisions compare with the core-only candidate (176 differ from
cb6621b). Of the GuitarSet +0.160 rhythm onset F1 gain, +0.111 comes from grid4;
+0.049 is the rhythm fix. Real development excerpt ratios are recall-only, and ZERO
attack support fell 0.89 to 0.59. The reused 70-stem Slakh study shows keys gains mainly
in recall; chord Jaccard is conditional on matched groups and synth gains concentrate in a few
items. The reused 32 synth release study supports small final-part offset gains, not established
raw-stage or duration gains. TAB exact string/fret is conditional; see the benchmark.
Synth-pad/digital-piano cover behavior is retained; synth-lead also lacks native synth fit.
Named strings/brass are not harmonic inputs.
