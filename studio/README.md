# Studio

Prepare a recording and its timeline, inspect aligned stems, estimate notes, and turn the
reviewed evidence into playable band parts, scores, practice audio, and performance cues.
Run these commands from `studio/`. Use Python 3.11 or later with uv. The Mac setup below uses
Python 3.12 and FFmpeg. Use Python 3.12 on Apple Silicon for the optional separation runtime.

## Set up and run

Studio uses its own `.venv`; the local Music Copy and MSST interpreters are under
`environments/`. Keep them separate when running `uv sync` or `uv run`.
See [Studio setup](usage.md#start-the-studio).

```sh
uv sync --locked --python 3.12 --extra pdf
uv run --locked --no-dev python -m studio run reference.wav runs --backend dsp
```

This setup includes development and PDF dependencies. A runtime-only sync with
`--no-dev` removes development packages, and omitting `--extra pdf` removes PDF packages
from the same environment. To keep a separate runtime-only environment, set
`UV_PROJECT_ENVIRONMENT` to a different path before syncing or running it.

Pass the library directory as the second argument to `studio run` to create a new session there.

| Task | Command and details |
| --- | --- |
| Prepare the recording and timeline | `uv run --locked --no-dev python -m recording_timeline runs/example --title Example --input /path/to/mix.wav`. See [timeline setup and bundle format](docs/recording-timeline.md) for the timeline-only environment and optional extras. |
| Verify a timeline or extract aligned stems | `python -S -m stem_analysis inspect-timeline /path/to/recording/manifest.json`. See [stem bundles](docs/stem-bundles.md) for `separate`, models, and layer evidence. |
| Inspect stems or transcribe notes | `python -m audio_transcription inspect-stems /path/to/stems/manifest.json` uses the standard library. See [transcription](docs/audio-transcription.md) for the DSP and Basic Pitch commands and the results. |
| Arrange a timeline or passage | `uv run --locked --no-dev python -m studio run /path/to/manifest.json /path/to/library --backend dsp`. See [Studio usage](usage.md) for the CLI workflow, `rearrange.py`, profiles, scores, and guide audio. |
| Prepare, inspect, or resume a Music Copy run | `./mcopy run "Artist - Song" --input /path/to/mix.flac --stages source analysis`. See [Music Copy setup](docs/music-copy.md) for its separate Python, model assets, and saved runs. |
| Inspect or resume a stem plan | `uv run --locked --no-dev python -m studio separation status --plan /path/to/separation.json`. See [local separation](docs/local-separation.md) for the existing commands and runtimes. |
| Prepare or analyze a PDF score | `uv run --locked --extra pdf python -m score_pdf prepare /path/to/score.pdf --output runs/score/prepared`. See [PDF score analysis](docs/score-analysis.md) for crops, local OMR, and draft MIDI. |

On this Mac, local assets are in the main checkout's Git-ignored `~/Music/music-lab/studio/`
directories.
Music Copy defaults to `studio/runs/music-copy`. The earlier Rearrange and Music Copy runs
are archived under `/Volumes/external/music/archive/`; use `--run-root` or `MCOPY_RUN_ROOT` to select
an existing Music Copy run root. Check recorded paths and identities before resuming.
In the main checkout, `MCOPY_ASSETS_ROOT` and `MCOPY_PYTHON` are not required. From another
worktree or checkout, run `export MCOPY_ASSETS_ROOT="$HOME/Music/music-lab/studio"` to use those assets.
The Music Copy interpreter, Basic Pitch and the default Demucs cache use the same assets root.
See [audio setup](docs/audio.md) and the [local asset layout and Music Copy setup](docs/music-copy.md#runtime-and-assets).

For the five-piece band, pass `--profile band-live` to the Studio run. The allocator
reserves core parts, then covers additional source notes using available guitar,
piano or synth capacity. See the [arrangement engine](docs/arrangement-engine.md)
for its limits, source coverage cues and the offline MIDI benchmark.

For the independent key-accuracy research harness and external results, see
[key accuracy](research/key-accuracy.md).

Full-song recording and Studio section candidates use beat-synchronous spectral
recurrence, with section role and repetition evidence for rehearsal cues. See
[section accuracy](research/structure-accuracy.md) for the annotated benchmark.

The [ground-truth transcription benchmark](research/transcription_gt/README.md) measures
raw note candidates against public annotated audio/MIDI on separate tuning and test splits.
The [non-band audio benchmark](research/nonband_audio/README.md) evaluates residual note
recovery and family attribution on the same frozen separated mixtures through band-live.

For an identified MiniFreak synth stem, `--synth-pitch-ranker` opts into an experimental
harmonic-layer and register hypothesis selector. The regular Basic Pitch synth decoder and
release estimator remain the default: the selector improved the independent MiniFreak
render benchmark but not Slakh register accuracy. See [synth pitch accuracy](research/synth-pitch.md)
for the split, commands, measured limitations and review status.
The [guitar mixture benchmark](research/guitar-mix-notes.md) measures those
raw notes after default guitar separation on controlled, independently annotated
electric guitar performances.

The [live-condition benchmark](research/live-transcription.md) adds paired room, crowd,
spill and codec ablations, and replays aligned cached separator outputs.

For other synth material, `--synth-pitch-combined` selects a separate calibrated
waveform/neural timing and register combiner with clip-level abstention. The independent
118-item guard confirmation improved onset F1 (0.491 to 0.589) and conditional register
MAE (2.870 to 2.546 semitones). It remains opt-in pending broader real-song verification. See [general synth pitch accuracy](research/general-synth-pitch.md).

Guitar TAB keeps the allocated pitches and ties, then selects a continuous legal string/fret
path. Model-assisted guitar analysis also saves candidate string probabilities when the local
pinned TabCNN checkpoint and its CPU runtime are available. DSP-only, older score sources,
and unsupported audio formats preserve the original admitted fingering. See
[the GuitarSet string/fret benchmark](research/tab-strings.md) for the split and reproduction.

Experimental single-note palm-mute marks are **off by default**. Opt in with
`studio run --guitar-palm-mute` only for standalone guitar recordings explicitly
supplied as a guitar stem identical to the reference decoded audio. The measured
held-out 50 ms TAB precision is **67.35% DI / 66.00% amp**, below the frozen 80% target;
treat these marks as candidates to review, not reliable playing instructions.
Distinct supplied stems, separator estimates, and prepared recording manifests abstain
even when opted in. The evidence stays on the original source attack; a removed,
edited, held, ambiguous or incompatible written note receives no mark.
The individual TAB PDFs use step/string cues and the MusicXML uses note-linked technical
text. This does not change note timing, pitch, fingering, playback or stem audio.
See [guitar technique evaluation](research/guitar-technique.md) for the frozen gates
and their limitations. Vibrato, bends, slides, legato and dead notes remain unmarked
pending reliable independent evidence or string placement.

Run `make check` for model-free tests and the static Python checks.
See [development and tests](usage.md#development-and-tests) for setup and separate checks.

Studio's estimated score chords use tuning-corrected harmonic chroma, bass context,
the estimated global key, and a smoothed chord sequence. The mix/single-stem and
explicit DSP multiple pitched stem routes use separately selected decoder parameters.
Other multiple pitched stem backends retain the note-grid harmony map pending validation.
The estimates remain hypotheses;
supplied chords and existing score key-spelling rules take precedence. See
[chord recognition accuracy](research/chord-accuracy.md) for the reproducible
evaluation commands and data scope.

For labelled separation benchmarks and controlled live-like conditions, see
[the offline research utilities](research/README.md). They use separate external data
and do not change the default separation path.
