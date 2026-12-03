# Rearrange

A local command-line rehearsal studio for turning a reference recording into a band arrangement.
Import a mix or a mix with aligned stems, review the evidence against the recording, and choose
a lineup. Each version retains its full score, separate performer charts, practice audio,
MIDI, rehearsal cues and phrase-by-phrase decisions.

## Start the studio

Use Python 3.11 or 3.12, uv, and FFmpeg on your PATH for compressed formats.
Studio includes the [stem bundle and separation commands](docs/stem-bundles.md).

The local worker environments and model assets use the default layout under the main
checkout's `~/Music/music-lab/studio/`. In that checkout no assets override is needed. From
another worktree or checkout, run `export MCOPY_ASSETS_ROOT="$HOME/Music/music-lab/studio"`.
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
Prepared timeline manifests retain their existing grid, and programmatic analysis defaults are
unchanged. Set a first downbeat in source seconds, tempo or meter using the command options.
Opening an existing session leaves its saved files unchanged. Re-rendering uses the improved
arrangement rules, including profiles that do not opt into non-band coverage.
The source JSON records the timeline, track measures,
uncertain phrases and analysis provenance. Each track can have raw/model or quantized source MIDI.

Choose a profile JSON. Profiles support 1–16 performers, skill 1–5,
MIDI range 12–127, simultaneous note limits and instrument switches with available rest bars.
Opt in to simultaneous backing vocals and enter that performer’s vocal range and skill.
See `profiles/` for examples.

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
worktree or checkout, run `export MCOPY_ASSETS_ROOT="$HOME/Music/music-lab/studio"` to select the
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
All options use the stock checkpoint decoder (note bias 0.0); they require at least one aligned
stem of each requested family. They can be combined and persist through retries and reanalysis.
Unselected tracks still use the requested Studio backend. A missing asset or failed specialist
stops the run rather than silently falling back. These are opt-ins, not new defaults.

```sh
uv run --locked python -m studio run reference.flac runs --backend auto \
  --stem rhythm-guitar=guitar.flac --stem synth-pad=synth.flac --stem keys=piano.flac \
  --tsumugi-guitar --tsumugi-synth --tsumugi-keys
```

The isolated held-out benchmark supports Tsumugi for synth and piano/organ: stock onset
F1 0.372 and 0.824 vs product Basic Pitch 0.227 and 0.671, with offset F1 0.243 and
0.615 vs 0.044 and 0.336. Synth absolute pitch accuracy remains limited and octave
label uncertainty persists. For acoustic guitar accompaniment, stock Tsumugi improves
onset/offset F1 0.805/0.361 vs Basic Pitch 0.696/0.337. Solo note duration accuracy is
worse (offset F1 0.663 vs 0.768), so keep Basic Pitch as the default and prefer it when
solo durations are central. In the small controlled separated-stem comparison, Tsumugi
was worse than Basic Pitch on all three SW-separated guitar clips (stock onset/offset
0.197/0.178 versus 0.381/0.228); do not prefer it for separated guitar by default.
Stock Tsumugi improved the six Mega-separated synth clips (0.270/0.193 versus
0.188/0.081), but the four separated piano/organ clips had no clear pooled advantage.
MuScriptor had the highest separated synth onset/offset (0.298/0.243) on these six
clips, but was substantially worse on the full isolated synth cohort and remains
research-only pending broader confirmation. These small synthetic subsets do not
establish live-recording superiority. See the
[benchmark methodology](research/transcription_gt/README.md).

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
