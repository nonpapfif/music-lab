# Music Copy workflows in Studio

Music Copy prepares a reference recording, tracks its source and instrument evidence, runs
local separation, and generates guitar, keyboard, and bass performance drafts. It keeps
resumable run state.

## Runtime and assets

On this Mac, the local assets are installed in the main checkout's `~/Projects/music/music-lab/studio/`.
The default assets root is the executing checkout's `studio/`. The directories below are
ignored by Git, so other worktrees and checkouts do not contain them automatically.
In the main checkout, run commands without setting `MCOPY_ASSETS_ROOT` or `MCOPY_PYTHON`.
To use the installed assets from another worktree or checkout, set:

```sh
export MCOPY_ASSETS_ROOT="$HOME/Projects/music/music-lab/studio"
```

The Music Copy interpreter is selected from that assets root unless `MCOPY_PYTHON` is set.

| Studio path | Contents |
| --- | --- |
| `environments/musiccopy/` | Music Copy interpreter and Torch packages |
| `environments/msst/` | Separate local separation model interpreter |
| `environments/score-omr/` | Local PDF score recognition interpreter and weights |
| `models/basic-pitch/`, `models/torch/` | Local Basic Pitch and Demucs checkpoints |
| `models/separation/`, `models/transcription/`, `models/music-understanding/` | Symlinks to the corresponding directories under `/Volumes/external/rearrange/models/` |
| `vendor/msst/`, `vendor/tsumugi/` | Local model source code |
| `tools/lilypond/` | Local score engraving compiler |

The 2026-12-02 relocation check matched the earlier results exactly for a 20-second
separation and a Tsumugi run. Mount the external disk before using its linked model assets.
On a new installation, set up a
separate Music Copy environment from `studio/` if it does not already exist:

```sh
uv venv --python 3.12 environments/musiccopy
uv pip install --python environments/musiccopy/bin/python -r musiccopy/requirements.txt
```

The following variables are optional overrides for other installations or existing runs:

| Variable | Purpose | Default |
| --- | --- | --- |
| `MCOPY_PYTHON` | Absolute path to a different Music Copy Python interpreter. | `environments/musiccopy/bin/python` under the assets root |
| `MCOPY_ASSETS_ROOT` | Absolute path to a different directory containing `models/`, `vendor/`, `tools/`, and `environments/`. | The executing checkout's `studio/` |
| `MCOPY_CONFIG` | Absolute path to an existing Music Copy `config.json` with local settings. | This checkout's `config.json` |
| `MCOPY_RUN_ROOT` | Override the run directory in the configuration. `--run-root` takes precedence. | `runs/music-copy/` under this checkout with the bundled configuration |

Replace `STEM_ANALYSIS_ASSETS_ROOT`, which Studio no longer reads, with `MCOPY_ASSETS_ROOT`
only when a different assets root is needed. Use absolute paths for children that run from
another directory. Studio uses a separate `.venv`; if overriding `UV_PROJECT_ENVIRONMENT`,
do not point it to the Music Copy or MSST environment.

Music Copy uses Torch 2.11 independently of Studio's optional Demucs runtime. MSST and Music
Copy load `stem_separation` from `studio/`. The local score stage needs Tsumugi's code and
checkpoints; the PDF option needs the configured LilyPond compiler. The TabCNN tool originally
used `environments/muscriptor`, which is not installed in the current layout.
Run `python -m studio copy doctor` to report the local model environment and transcriber.

Historical runs are under `/Volumes/external/music/archive/music-copy-lab/runs/` and
`/Volumes/external/music/archive/rearrange/runs/`. Separation registry entries may use paths relative
to the assets root; existing absolute paths retain their original meaning. Archived plans and
saved manifests may name the previous locations of inputs, outputs or model files. Reconcile
paths and verify hashes before resuming. In particular, changing a resolved model path can
change its saved identity even if the bytes are identical. Use a new work directory if the
resolved plan hash differs from the saved workflow. Point `MCOPY_CONFIG` to the original
settings if needed and use `--run-root` to select the archived run root.
See the [local-first workflow](local-separation.md) and [MVSep workflow](mvsep-workflow.md).

## Prepare and import a recording

```sh
uv run --locked python -m studio copy run "Artist - Song" --input /path/to/reference.flac \
  --stages source analysis --run-root /path/to/copy-runs
uv run --locked python -m studio copy status RUN_ID --run-root /path/to/copy-runs
uv run --locked python -m studio copy resume RUN_ID --run-root /path/to/copy-runs
uv run --locked python -m studio run /path/to/copy-runs/RUN_ID/source/input.flac /path/to/studio-runs \
  --stem guitar=/path/to/aligned/guitar.flac --profile five-piece
```

Use the parent directory of the run ID for `--run-root` to look up an existing run. External
run roots require the volume to be mounted. `status` reports the saved paths. A historical run
with paths to a previous mount needs its inputs and saved paths reconciled before resuming from
that location. A resume can update the run state and delivery. The package move changes the
score revision, so the next resume may publish scores under a new revision. Earlier scores
remain in place. Verified source, stems, and note candidates are reused.

The stems must match the exact prepared interval, including any start or end trim. Supply each
aligned stem as a separate `--stem NAME=PATH` option.

Request Music Copy score drafts with `--parts guitar keyboard bass` and the `musicxml`, `pdf`,
`mid` or `mp3` formats. The default `copy run` stages include separation, score and effects.
Review `review.json` for omissions, identity checks, unresolved tuning and roles, and the
required listening review. Vocal notation remains unsupported in this workflow.

Supply a recording file or YouTube URL. Analysis and effects report measured audio features.
`status` can read runs saved with paid processing enabled and a positive budget. Resuming those
runs exits with a message and preserves all saved files. Start a new run for local results.
The separate MVSep workflow requires an explicit job allowance for new submissions. Saved,
identifiable MVSep jobs can be collected without a new submission allowance. ZIP delivery,
verified lossless storage and MP3 recovery retain the recorded input and output identities.

## Tools and verification

| Location | Responsibilities |
| --- | --- |
| `musiccopy/workflow.py` | Source preparation and resumable workflow with duration checks and delivery |
| `stem_separation/` | Plan runner, Music Copy job, timeline bundles, and shared model worker |
| `musiccopy/transcription/` | Local analysis, transcription, engraving and experimental TabCNN |
| `tests/legacy/` | Music Copy regression tests |

Use `studio separation` for plan checks, status, launch, execution, or validation. See
[TabCNN](tabcnn-pilot.md) for its model and usage.
The `./mcopy` launcher is available from `studio/`. For direct commands, run the module
with `python -m` from `studio/` using the appropriate interpreter.

Run `make check` from `studio/` to include the Music Copy regression tests.
The optional LilyPond tests use the compiler under the assets root.
