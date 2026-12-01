# Music Copy workflows in Studio

Music Copy prepares a reference recording, tracks its source and instrument evidence, runs
local separation, and generates guitar, keyboard, and bass performance drafts. It keeps
resumable run state.

## Runtime and assets

From `studio/`, set up a separate Python environment for Music Copy.

```sh
uv venv --python 3.12 environments/musiccopy
uv pip install --python environments/musiccopy/bin/python -r musiccopy/requirements.txt
```

Set these path variables to choose a different interpreter, asset location, configuration, or
run root:

| Variable | Purpose | Default |
| --- | --- | --- |
| `MCOPY_PYTHON` | Absolute path to the Music Copy Python interpreter. On an existing MusicCopyLab installation this can be its `.venv/bin/python`. | `environments/musiccopy/bin/python` under the assets root |
| `MCOPY_ASSETS_ROOT` | Absolute path to the directory containing `models/`, `vendor/`, `tools/`, and `environments/`. | `STEM_ANALYSIS_ASSETS_ROOT` if set, then `studio/` |
| `MCOPY_CONFIG` | Absolute path to an existing Music Copy `config.json` with local settings. | This checkout's `config.json` |
| `MCOPY_RUN_ROOT` | Override the run directory in the configuration. `--run-root` takes precedence. | `runs/music-copy/` under this checkout with the bundled configuration |

If both asset variables are set, they must point to the same directory.

To use an old MusicCopyLab environment, set its interpreter and keep its existing assets:

```sh
export MCOPY_ASSETS_ROOT="/absolute/path/to/old/music-copy"
export MCOPY_PYTHON="$MCOPY_ASSETS_ROOT/.venv/bin/python"
export UV_PROJECT_ENVIRONMENT="$PWD/environments/studio"
```

Set these before the first Studio `uv sync` or `uv run` to preserve the original Music Copy
runtime and its Torch packages. If the old interpreter already lives in
`environments/musiccopy/bin/python`, use that path for `MCOPY_PYTHON`.

Music Copy uses Torch 2.11 independently of Studio's optional Demucs runtime. MSST uses
`environments/msst` under the assets root. Both load `stem_separation` from `studio/`.
Keep `UV_PROJECT_ENVIRONMENT` set when using a nondefault Studio environment.
The TabCNN and MuScriptor tools use
`environments/muscriptor` there. The local score stage needs Tsumugi's code and checkpoints.
The PDF option needs the configured LilyPond compiler. Run `python -m studio copy doctor`
to report the local model environment and transcriber.

New separation registry entries may use paths relative to the assets root. Existing absolute
model paths keep their original meaning. When resuming an original run, use the assets
directory's original absolute path in `MCOPY_ASSETS_ROOT` so hashes that include the model
paths still match. Point `MCOPY_CONFIG` to the original settings for its run root.
If that configuration uses a relative run root, also set `MCOPY_RUN_ROOT` to the old run
directory's absolute path. The bundled separation plan resolves relative paths under
`studio/`. Use an absolute-path plan to reopen an existing workflow in place.
See the [local-first workflow](local-separation.md) and
[MVSep workflow](mvsep-workflow.md).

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

Use the browser upload form to open the same prepared mix and stems.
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
The launchers `./mcopy` and `./run-mvsep.command` are available from `studio/`. For direct
commands, run the module with `python -m` from `studio/` using the appropriate interpreter.

Run `make check` from `studio/` to include the Music Copy regression tests.
The optional LilyPond tests use the compiler under the assets root.
