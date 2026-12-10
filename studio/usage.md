# Rearrange

A local command-line rehearsal studio for turning a reference recording into a band arrangement.
Import a mix or a mix with aligned stems, review the evidence against the recording, and choose
a lineup. Each version retains its full score, separate performer charts, practice audio,
MIDI, rehearsal cues and phrase-by-phrase decisions.

## Start the studio

Use Python 3.11 or 3.12, uv, and FFmpeg on your PATH for compressed formats.
Studio includes the [stem bundle and separation commands](docs/stem-bundles.md).

The local worker environments and model assets use the default layout under the main
checkout's `~/Projects/music/music-lab/studio/`. In that checkout no assets override is needed. From
another worktree or checkout, run `export MCOPY_ASSETS_ROOT="$HOME/Projects/music/music-lab/studio"`.
Studio's own `.venv` is separate from `environments/musiccopy` and `environments/msst`.
See the [asset layout](docs/music-copy.md#runtime-and-assets) for external model links and
optional overrides.

From `studio/`:

```sh
uv sync --locked --python 3.12 --extra pdf --extra separation
uv run --locked --no-dev --extra separation python -m acoustic.setup_model
```

The optional `separation` extra installs CPU Demucs, Torch, Torchaudio and ONNX Runtime. The
optional `demucs` extra provides the same pinned Demucs runtime for stem bundle extraction.
The setup command downloads and verifies the Basic Pitch checkpoint. Demucs may download its
checkpoint the first time a selected model runs. Default model storage is `models/`.
The arrangement CLI runs locally without a cloud service or API key.
To use only supplied stems or spectral estimates:

```sh
uv sync --locked --python 3.12 --extra pdf
```

These commands keep development and PDF packages installed in the shared environment.
A runtime-only sync with `--no-dev` removes development packages, and omitting
`--extra pdf` removes PDF packages. To maintain a separate runtime-only environment,
set `UV_PROJECT_ENVIRONMENT` to a different path (for example,
`$PWD/environments/studio-runtime`) before its `uv sync` and `uv run` commands.

## Arrange and rehearse

Import a mix and optional aligned stems with unique names such as `bass`, `vocals` or `guitar`.
Auto prefers supplied stems, then installed Demucs, then a spectral mix estimate.
A cached six-source checkpoint enables guitar and piano estimates. Use `--backend demucs-6s`
to request it explicitly. DSP on a mix estimates a dominant line. WAV/AIFF/FLAC use libsndfile;
common compressed inputs also use FFmpeg. The combined input limit is 256 MiB, with up to eight
aligned stems.

Choose one, two or four steps per beat. For a new audio file, `studio run` defaults to four
to retain sixteenth-note attacks; use `--steps-per-beat 2` for the previous eighth-note grid.
New imports through `StudioService` likewise default to four when `AnalysisOptions.steps_per_beat`
is omitted. Reanalysis with that option omitted retains the effective saved grid: an active
prepared timeline takes precedence over a conflicting legacy session field, and raw sessions
without a grid field retain their two-step fallback. Pass 1, 2 or 4 explicitly to change it.
Prepared timeline imports use their recorded grid. A changed grid invalidates the prepared
clock for the new analysis revision only.
The lower-level `analyze_audio` and
`AudioAnalyzer` defaults remain two for direct callers and reproducible experiments.
Set a first downbeat in source seconds, tempo or meter using the command options.
For mixed quarter-note meters or declared swing, pass
[`--meter-map`](README.md#declared-meter-changes-and-swing); omission preserves the existing
uniform grid.
Opening an existing session leaves its saved files unchanged. Re-rendering uses the improved
arrangement rules, including profiles that do not opt into non-band coverage.
The source JSON records the timeline, track measures,
uncertain phrases and analysis provenance. Each track can have raw/model or quantized source MIDI.

Choose a profile JSON. Profiles support 1–16 performers, skill 1–5,
MIDI range 12–127, simultaneous note limits and instrument switches with available rest bars.
Opt in to simultaneous backing vocals and enter that performer’s vocal range and skill.
See `profiles/` for examples.
For experimental core keyboard/synth layer sharing, copy the desired profile and set
`"share_keyboard_layers": true` at the top level of that JSON. Use its path with `--profile`
or the direct arrangement command. Omit the field (or set it to false) for the existing
allocation and alias policy. The option does not change transcription or separated audio.

Use `--profile band-live` for the five-player live lineup confirmed on 2026-12-02:
vocals, drums, bass, a dedicated keyboardist who also plays the MiniFreak, and a performer
switching between a Fender Miyavi Telecaster and keys. The profile uses the existing
keyboard and synth ranges, polyphony limits and skill settings as planning defaults.

- The guitar range ends at MIDI 85 (first string, fret 21 in standard tuning). This is a
  conservative limit based on the [Kurosawa retailer specification](https://www.kurosawagakki.com/fender/miyavi-telecaster/)
  listing 21 frets; another database lists 22, and Fender's specification was not verified.
  The named Miyavi Telecaster setup also limits each realized string to fret 21 and applies
  the four-finger constraint, including saved profiles without `cover_non_band`. Generic
  guitar setups retain their 24-fret search reach. Check chord shapes in rehearsal.
- The [Arturia MiniFreak specifications](https://www.arturia.com/products/hardware-synths/minifreak/overview)
  list 6 voices and 37 keys. The profile's unconfirmed MIDI 36–84 synth range exceeds a single
  37-key position and relies on octave shifts.
- The user's keys measures retain guitar-style octave clefs in the shared part. The known
  Miyavi Telecaster model selects the physical fret constraint; other model labels are
  descriptive.
- The profile reserves one idle bar for a guitar/keys switch and uses the existing zero-bar
  keyboard/synth switch assumption for the keyboardist. The real instruments, all keyboard
  ranges and switch times have not been physically verified. The dedicated keyboardist's other
  keyboards and the switching performer's keyboard remain unspecified.

Open full or individual PDFs to print, import MusicXML into notation software or practice with
the synthesized guide. Guitar and bass charts also include TAB. Each player also receives a
FLAC solo guide and a minus-one mix. Review arrangement decisions and effect cues.
Audio-derived notes, downbeats, instrumentation, chord/key labels and effect candidates need
listening review. Relative energy is a level measurement and can include bleed. Model source
labels can group several instruments. Confident allocation to a performer does not confirm how
parts were played on the recording.
Named strings, brass and woodwind stems contribute to both note-based harmony and the
existing spectral harmony route where that route is enabled. Percussion and vocal stems
remain excluded from those harmonic-stem inputs. Digitally silent or empty layers do not
count as additional harmonic sources or disable the active guitar's spectral harmony route.
Adjacent estimated keys with the same tonic pitch class and mode use one printed
signature. The first regional estimate's legal printed spelling takes precedence within
that run; supplied keys and the original source evidence are unchanged.
[Audio methods, model provenance and limitations](docs/audio.md).

## Command line

```sh
uv run --locked --extra separation python -m studio run reference.wav runs --profile six-piece
uv run --locked python -m studio run reference.flac runs --backend dsp --bpm 104 \
  --meter 4 --steps-per-beat 2 --first-downbeat 0.24 --stem bass=bass.flac --profile profiles/five-piece.json
```

The command prints the session ID, revised source and arrangement directory. A failed run exits
nonzero. Existing sessions remain in the library. Pass a prepared
[timeline manifest](docs/recording-timeline.md) as the input to keep its aligned audio, exact grid,
section map, timing evidence, and revision. To arrange a hand-authored passage or a
[`source.json` from DSP transcription](docs/audio-transcription.md#results) directly:

```sh
uv run --locked python rearrange.py examples/passage.json examples/two-guitars.json out/example
```

Direct CLI failures append a record to `audit.jsonl` in the parent of the requested output
directory (for example, `out/audit.jsonl`). The error includes the job ID for that attempt.

The dry mix is `guide.wav`. When a measured cue matches a declared performer effect,
`guide-effects.wav` auditions the same arrangement and timing with that live approximation.
The cue sheet identifies the device, measurement and bypass point. Personal FLACs stay dry.

## Guitar performance cues

For a dedicated standalone guitar recording, supply the same recording as a guitar
stem. The model-assisted route can print strict palm-mute cues by default.
Pull-offs are off unless explicitly requested:

```sh
uv run --locked python -m studio run guitar.wav runs --backend auto \
  --stem guitar=guitar.wav
```

Opt in to experimental pull-off cues (independent of palm muting):

```sh
uv run --locked python -m studio run guitar.wav runs --backend auto \
  --stem guitar=guitar.wav --guitar-pull-off
```

Observed pull-off precision was 100% on Oslo protocol windows (4/4, conditional
exact 95% interval 39.8–100%, F1 0.320) and 108 audited EG-IPT DI clips
(3/3, 29.2–100%, F1 0.400). The paired mic transfer also gave 3/3
(29.2–100%). These are not exact human note-time or original-fingering
measurements. Four alternate-picked Guitar-TECHS P2 scales produced 33
false cues (3.06/min, above the 0.5/min gate); review before playing.

Opt in to the broader experimental palm-mute rule with `--guitar-palm-mute`:

```sh
uv run --locked python -m studio run guitar.wav runs --backend auto \
  --stem guitar=guitar.wav --guitar-palm-mute
```

The strict default requires raw/grid agreement within 10 ms and the measured
attack/grid agreement within 20 ms; its fresh AG-PT 50 ms actual TAB precision
was 100% (16/16, exact conditional 95% interval 79.4–100%, low recall).
In repeated electric Guitar-TECHS P2 DI/amp transfer it was 83.33% in each
(5/6, 35.9–99.6%). The broader policy has 85.37% DI (35/41, 70.8–94.4%)
and 91.18% amp (31/34, 76.3–98.1%) precision there, but some same-player
hardware transfers still fall below 80%. These point estimates have wide
intervals; review before playing. Strict PM produced no false marks on 405
distinct IDMT ordinary controls (312 single-note, 88 chord, 5 excerpts,
1044.21 s) or on the four alternate-picked scales. Its exact one-sided 95%
upper bound is 0.737% for a similar independent IDMT control file with any
false mark (0/405). This is scoped to that control set and file-level
endpoint; not a guarantee for other performances. The explicit option
selects the broader policy, not a change to note timing or fingering.

The choices are saved independently with the session and retained on retry,
re-render and reanalysis. API callers can opt in with
`AnalysisOptions(guitar_pull_off=True)` or disable with
`AnalysisOptions(guitar_pull_off=False)`. Earlier pull-off evidence without
this selection is not printed; reanalysis is required to enable the cue.
API callers can select the broader PM policy with
`AnalysisOptions(guitar_palm_mute=True)` and return to the strict default
with `AnalysisOptions(guitar_palm_mute=False)`. Earlier palm-mute evidence
lacks the new attack-clock gate and is ignored; reanalyze the standalone
recording. Distinct supplied stems, separator estimates, prepared recording
manifests and DSP-only analysis abstain regardless of selection. A prepared
session retains this restriction after reanalysis with a different clock and
after reopening; re-rendering cannot revive earlier erroneous guitar evidence.
See [round-two evaluation](research/guitar-motion.md).

## Music Copy workflows

Use the Studio CLI to prepare or resume a recording and run a local-first stem plan.
Music Copy uses its own Python environment and checkpoints. Its default run
directory is `runs/music-copy/` under this checkout.

```sh
uv run --locked python -m studio copy run "Artist - Song" \
  --input /path/to/reference.flac --run-root /path/to/copy-runs
uv run --locked python -m studio copy status RUN_ID --run-root /path/to/copy-runs
uv run --locked python -m studio separation check --plan /path/to/separation.json
```

Studio can import the prepared `source/input.flac` and aligned FLAC stems from the same run.
Pass each stem as `--stem NAME=PATH` to `studio run`. The user-supplied stem labels and hashes are recorded in Studio's analysis
evidence. See [Music Copy setup and commands](docs/music-copy.md).

Add `--tsumugi-bass` to use Music Copy's local Tsumugi bass candidates instead of
Studio's normal bass note source. The option requires an aligned bass stem (supplied
or separated by the selected backend), the Music Copy interpreter at
`environments/musiccopy/bin/python` and `vendor/tsumugi` plus
`models/transcription/bass_v2.pth` under the Studio assets root. When running from another
worktree or checkout, run `export MCOPY_ASSETS_ROOT="$HOME/Projects/music/music-lab/studio"` to select the
main checkout's assets. Use `MCOPY_PYTHON` only to select a different interpreter.

```sh
uv run --locked python -m studio run reference.flac runs --backend auto \
  --stem bass=bass.flac --stem guitar=guitar.flac --tsumugi-bass
```

Other tracks use the selected backend as before. Bass candidates use the recording's
existing grid and Studio's spectral, attribution, and playability checks. The raw
worker JSON is retained in the analysis audio folder; its notes have no confidence
field, so Studio uses a fixed, uncalibrated weight of 0.5. The session manifest records
the opt-in and the bass track identifies its transcription backend. Missing assets
or a failed worker stop the run; there is no fallback for the opted-in bass track.

For the same isolated Music Copy worker, the other explicit family options are:

| Option | Eligible stem labels | Required checkpoint |
| --- | --- | --- |
| `--tsumugi-guitar` | guitar, lead-guitar, rhythm-guitar and recognized guitar aliases | guitar_v1_5.pth |
| `--tsumugi-synth` | synth, synth-lead, synth-pad and recognized synthesizer aliases | other_v1_5.pth |
| `--tsumugi-keys` | keys, piano, organ, digital-piano, harpsichord and recognized keyboard aliases | other_v1_5.pth |

The synth and keys options use the existing Music Copy keyboard model and instrument filter.
They select separate source families, so selecting synth does not change other keyboard tracks.
All options use the stock checkpoint decoder (note bias 0.0); explicit requests require at
least one aligned stem of each requested family. Different Tsumugi families can be combined and persist through
retries and reanalysis. `--tsumugi-synth`, `--synth-pitch-ranker` and `--synth-pitch-combined`
are mutually exclusive; the latter two remain compatible with `--tsumugi-keys`.
`--tsumugi-guitar` allows optional TabCNN string evidence from its own guitar stem, independent
of other tracks' decoders. The strict palm-mute default and experimental technique cues were
validated for Basic Pitch guitar notes, not Tsumugi. No automatic technique cues are inferred for
Tsumugi guitar, and combining it with `--guitar-palm-mute` or `--guitar-pull-off` is rejected.
The `guitar_from_mix` track marker identifies actual use of the verified separated-guitar
Basic Pitch route; it is absent when the Tsumugi guitar decoder is selected.
For explicitly supplied stems, a missing requested family is rejected before importing audio.
When reanalyzing through `AnalysisOptions`, explicitly disable an incompatible saved option
before switching; an omitted setting inherits the saved choice.
Other tracks still use the requested Studio backend. An explicit specialist request with
missing assets or a failed worker stops the run.

For newly imported recognized synth stems, model-assisted Studio analysis selects Tsumugi
automatically when its assets are installed. Use `--no-tsumugi-synth` for Basic Pitch or
select either of its experimental pitch decoders explicitly. Automatic selection preserves
the available Basic Pitch/DSP route if the optional Tsumugi assets are absent; the source
records `synth_transcription_status`. DSP-only and custom transcriber analysis retain
their explicit routes. New synth sessions record automatic selection as `tsumugi_synth: null`;
an explicit true/false selection persists. Legacy sessions without the field retain
their previous decoder on reanalysis. An omitted reanalysis option preserves the session choice.

```sh
uv run --locked python -m studio run reference.flac runs --backend auto \
  --stem rhythm-guitar=guitar.flac --stem synth-pad=synth.flac --stem keys=piano.flac \
  --tsumugi-guitar --tsumugi-synth --tsumugi-keys
```

**Measured default:** the [prospective four-engine synth panel](research/synth-panel.md)
passed all four overall and 20 class noninferiority gates. Macro onset+pitch / onset+offset
F1 improved from 0.618/0.270 to 0.772/0.570 on 80 clean performances and from
0.350/0.133 to 0.452/0.299 on 40 separated versions. This is a MIDI-generated
test-only panel, with no human-performance or guide-score validation.

The earlier independent new-performance panel (generated and frozen after model publication)
historically improved raw onset+pitch / onset+offset F1 from 0.794/0.360 to 0.982/0.946 on eight isolated
synth clips, and from 0.476/0.185 to 0.633/0.507 on four separated synth clips. All four
isolated synth patches improved both metrics. On eight isolated piano/organ clips the pooled
score increased from 0.602/0.059 to 0.653/0.653, but church-organ onset F1 declined from
0.344 to 0.181 on one patch. Review keyboard results by patch. The panel uses two SoundFonts,
not microphone recordings or played keyboards; it does not establish a new default.

The [re-audit](../docs/accuracy-claims-corrections.md#pr-66) found that #40 admission
regressed the raw eight-clip macro onset score. The research alternative using pre-#40
admission with #47 release scored 0.841/0.311, but lost pooled onset and full Slakh guide
accuracy. The retained Basic Pitch comparator is 0.794/0.360. Tsumugi figures are historical and
the SoundFont domain is close to its training render style. Real separated audio remains
unverified. At audited revision `009d491`, a verified SW bundle with Tsumugi guitar could
incorrectly carry `guitar_from_mix: true`. Newly analyzed tracks mark only the actual
verified Basic Pitch guitar route. Check the decoder in historical saved evidence.

The retrospective public-corpus comparison uses historical Basic Pitch at master `8dc32be`
(including PR 47 release refinement and PR 63 verified SW-guitar decoding). The 32 isolated
Slakh synth clips score 0.232/0.068 with Basic Pitch and 0.372/0.243 with stock Tsumugi;
six separated synth clips score 0.190/0.075 and 0.270/0.193 respectively. Both Tsumugi and
MuScriptor have Lakh MIDI training ancestry, the source of Slakh's compositions; exact
track overlap is unknown. Basic Pitch documents GuitarSet and Slakh training data. These
public-corpus scores are held out from local threshold selection, not verified training-held-out
accuracy. Basic Pitch trained on approximately 90% of GuitarSet; Slakh test overlap is unresolved.
The 38 isolated Slakh piano/organ stems improve from 0.671/0.336 to 0.824/0.615.
GuitarSet accompaniment improves from 0.696/0.337 to 0.805/0.361, but solo offset F1 declines
from 0.768 to 0.663. Keep Basic Pitch as the default for guitar and keys, including separated
guitar: on the three retrospective verified SW clips, current Basic Pitch scores 0.503/0.346
versus stock Tsumugi 0.197/0.178. MuScriptor remains research-only. The small independent
synthetic guitar panel cannot validate live guitar or microphone recordings. See the
[benchmark methodology](research/transcription_gt/README.md).

### Experimental MiniFreak pitch hypotheses

For a known MiniFreak synth stem, opt into the harmonic-layer pitch ranker:

```sh
uv run --locked python -m studio run reference.flac runs --backend auto \
  --stem synth=minifreak.flac --synth-pitch-ranker
```

The separately measured general synth combiner is selected instead with
`--synth-pitch-combined`. Use it for reviewed synth evidence, not as an automatic
arrangement correction. Both pitch options are mutually exclusive with each other and with
`--tsumugi-synth`.

```sh
uv run --locked python -m studio run reference.flac runs --backend auto \
  --stem synth=general-synth.flac --synth-pitch-combined
```


This requires an aligned recognized synth-family stem and the existing Basic Pitch checkpoint.
It is not a default or a general synthesizer MIDI-register correction. The MiniFreak benchmark
on new patches replaying the same tuning phrase improved raw
onset/pitch scores mostly through deletion of false notes; conditional register MAE is
not independent full-output accuracy. The frozen Slakh register and guide MIDI measures did not
improve. Both pitch opt-ins retain the original calibrated #40 admission seed, even on combined
guard abstention; ordinary Basic Pitch retains #40 admission plus #47 release. Strong detune and
glide cases remain difficult. Review the result
against the ordinary Basic Pitch path before using it as a score. The option is recorded in the
session and source, survives retry/reanalysis, and only changes synth-family decoding, using
the frozen admission and release path before pitch hypotheses. No stem audio changes. DSP and custom transcriber routes cannot use it.
See [synth pitch accuracy](research/synth-pitch.md).

## Components and handoffs

| Component | Responsibility and output |
| --- | --- |
| `rearrange_studio/cli.py` | CLI entry point. Parses options and sends typed commands to the service. |
| `rearrange_studio.service.StudioService` | Application facade. Receives a `Recording` and `AnalysisOptions` or a revision-bound `ArrangementRequest`. Returns a job with a session ID and completion future. |
| `rearrange_studio.store.RunRepository` | File repository. Allocates opaque session IDs, publishes a manifest via atomic replacement and resolves registered artifact names. Each analysis or variant uses a separate folder. |
| `rearrange_studio.store.JobExecutor` | Bounded worker pool. Two running jobs and four total admitted jobs. Prevents parallel updates to one session and rejects stale revisions. Interrupted imports can be retried. |
| `rearrange_studio.audit.AuditLog` | Append-only JSONL audit per library, including timestamps, session/correlation IDs, phase, revision, backend and sanitized errors and causes. See `audit.jsonl`. |
| `rearrange_studio/workflow.py`, `rearrange_studio/demo.py` | Analyze or synthesize reference evidence. Apply scoped edits to a new revision and hand the result and lineup to the renderer. Original analysis and older variants retain their artifacts. |
| `acoustic/` | Analysis facade and pluggable separation/transcription strategies. Return timed bar/phrase evidence, model outputs and media provenance. |
| `arrangement/`, `arrangement/score/` | Validate source and profile, plan playable performer assignments and export concert-pitch scores, TAB, PDF, MIDI, synthesized practice WAV and effect cues. |
| `musiccopy/` | Music Copy pipeline, separation, transcription, and engraving. Each workflow emits its own run records and artifacts. |
| `score_pdf.py`, `homr_offline.py` | [PDF score analysis](docs/score-analysis.md) uses the optional `pdf` extra for previews, source-linked crops, and MusicXML/MIDI analysis. OMR uses a separate homr interpreter and keeps raw XML with its crop and log. |

## Development and tests

Run from `studio/`:

```sh
uv sync --locked --python 3.12 --extra pdf
make check
```

This runs Ruff lint/format, mypy and pytest, including the timeline, stem analysis, DSP transcription, Music Copy, and PDF score tests.
Run `uv run --locked pytest -q checks/test_stem_transcription.py` to check the DSP command alone.
The [audio checks](docs/audio.md#reproducible-quality-check) describe model and dataset exercises.
Model checkpoints, libraries, outputs and environment files are excluded from version control.
