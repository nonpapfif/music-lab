# Studio

Prepare a recording and its timeline, inspect aligned stems, estimate notes, and turn the
reviewed evidence into playable band parts, scores, practice audio, and performance cues.
Run these commands from `studio/`. Use Python 3.11 or later with uv. The Mac setup below uses
Python 3.12 and FFmpeg. Use Python 3.12 on Apple Silicon for the optional separation runtime.

## Set up and run

If you have an old MusicCopyLab `.venv`, select the two interpreters before the first
`uv sync` or `uv run`. Set `UV_PROJECT_ENVIRONMENT` to a separate Studio environment and
`MCOPY_PYTHON` to the old environment's `bin/python` to preserve its Torch packages.
See [Studio setup](usage.md#start-the-studio).

```sh
uv sync --locked --python 3.12 --extra pdf
uv run --locked --no-dev python -m studio run reference.wav runs --backend dsp
```

This setup includes development and PDF dependencies. A runtime-only sync with
`--no-dev` removes development packages, and omitting `--extra pdf` removes PDF packages
from the same environment. To keep a separate runtime-only environment, set
`UV_PROJECT_ENVIRONMENT` to a different path before syncing or running it.

Existing session libraries remain in place. Pass the library directory as the second argument to
`studio run` to create a new session there.

| Task | Command and details |
| --- | --- |
| Prepare the recording and timeline | `uv run --locked --no-dev python -m recording_timeline runs/example --title Example --input /path/to/mix.wav`. See [timeline setup and bundle format](docs/recording-timeline.md) for the timeline-only environment and optional extras. |
| Verify a timeline or extract aligned stems | `python -S -m stem_analysis inspect-timeline /path/to/recording/manifest.json`. See [stem bundles](docs/stem-bundles.md) for `separate`, models, and layer evidence. |
| Inspect stems or transcribe notes | `python -m audio_transcription inspect-stems /path/to/stems/manifest.json` uses the standard library. See [transcription](docs/audio-transcription.md) for the DSP and Basic Pitch commands and the results. |
| Arrange a timeline or passage | `uv run --locked --no-dev python -m studio run /path/to/manifest.json /path/to/library --backend dsp`. See [Studio usage](usage.md) for the CLI workflow, `rearrange.py`, profiles, scores, and guide audio. |
| Prepare, inspect, or resume a Music Copy run | `./mcopy run "Artist - Song" --input /path/to/mix.flac --stages source analysis`. See [Music Copy setup](docs/music-copy.md) for its separate Python, model assets, and saved runs. |
| Inspect or resume a stem plan | `uv run --locked --no-dev python -m studio separation status --plan /path/to/separation.json`. See [local separation](docs/local-separation.md) for the existing commands and runtimes. |
| Prepare or analyze a PDF score | `uv run --locked --extra pdf python -m score_pdf prepare /path/to/score.pdf --output runs/score/prepared`. See [PDF score analysis](docs/score-analysis.md) for crops, local OMR, and draft MIDI. |

Local assets and runs remain in their current directories. Music Copy defaults to
`studio/runs/music-copy`, with assets under `studio/`. Set `MCOPY_RUN_ROOT` or pass
`--run-root` for existing runs and set `MCOPY_ASSETS_ROOT` for existing models, tools and
worker environments. Use an absolute assets path for children that run from another directory.
Set `MCOPY_PYTHON` for an existing
Music Copy interpreter and `MCOPY_CONFIG` for a custom configuration. Basic Pitch and the
default Demucs cache use the same assets root. Set `TORCH_HOME` for a different Demucs cache.
See [audio setup](docs/audio.md) and [Music Copy setup](docs/music-copy.md).

Run `make check` for model-free tests and the static Python checks.
See [development and tests](usage.md#development-and-tests) for setup and separate checks.
