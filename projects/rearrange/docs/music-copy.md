# Music Copy workflows in Rearrange

Music Copy prepares a reference recording, tracks its source and instrument evidence, runs
local-first separation, and generates guitar, keyboard, and bass performance drafts. It keeps
resumable run state, native score verification, and an optional remote fallback.

## Runtime and assets

From the Rearrange checkout, use the sibling stem-analysis source and set up a separate
Python environment for Music Copy:

```sh
uv venv --python 3.12 environments/musiccopy
uv pip install --python environments/musiccopy/bin/python -r musiccopy/requirements.txt
```

Set these path variables to choose a different interpreter, asset location, configuration, or
run root:

| Variable | Purpose | Default |
| --- | --- | --- |
| `MCOPY_PYTHON` | Absolute path to the Music Copy Python interpreter. On an existing MusicCopyLab installation this can be its `.venv/bin/python`. | `environments/musiccopy/bin/python` under the assets root |
| `MCOPY_ASSETS_ROOT` | Absolute path to the directory containing `models/`, `vendor/`, `tools/`, `environments/`, and installed `.agents/skills/` links. | This checkout |
| `MCOPY_CONFIG` | Absolute path to an existing Music Copy `config.json` with local settings. | This checkout's `config.json` |
| `MCOPY_RUN_ROOT` | Override the run directory in the configuration. `--run-root` takes precedence. | `runs/music-copy/` under this checkout with the bundled configuration |

To keep existing `./mcopy` invocations working after updating a MusicCopyLab checkout in
place, optionally link the existing legacy environment into its new location:

```sh
mkdir -p environments
ln -s ../.venv environments/musiccopy
```

Use this link only when that checkout's `.venv` is the existing Music Copy environment.
Set `UV_PROJECT_ENVIRONMENT="$PWD/environments/studio"` before any Studio `uv sync` or
`uv run` in that checkout to preserve the existing environment. For an installation with a
Studio `.venv`, create a separate environment or set `MCOPY_PYTHON` to the legacy interpreter.

Music Copy uses Torch 2.11 independently of Studio's optional Demucs runtime. MSST uses
`environments/msst` under the assets root. When a dedicated interpreter does not have the
shared `stem-analysis` package installed, it looks for that package in the synchronized Studio
environment. Keep `UV_PROJECT_ENVIRONMENT` set when using a nondefault Studio environment.
The TabCNN and MuScriptor tools use
`environments/muscriptor` there. The local score stage needs Tsumugi's code and checkpoints.
The PDF option needs the configured LilyPond compiler. The model-enabled research workflows
require their locally installed skill links. Run `python -m studio copy doctor` to report
available components.

New separation registry entries may use paths relative to the assets root. Existing absolute
model paths keep their original meaning. When resuming an original run, use the assets
directory's original absolute path in `MCOPY_ASSETS_ROOT` so hashes that include the model
paths still match. Point `MCOPY_CONFIG` to the original settings for its run root.
The bundled Universe and KICK BACK separation plans use the input and output directories in
this checkout. For another recording, make a plan for that recording and bind its input and
instrument map. See the [local-first workflow](local-separation.md) and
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
that location. A resume can update the run state and delivery.

Use the browser upload form to open the same prepared mix and stems.
The stems must match the exact prepared interval, including any start or end trim. Supply each
aligned stem as a separate `--stem NAME=PATH` option.

Request Music Copy score drafts with `--parts guitar keyboard bass` and the `musicxml`, `pdf`,
`mid` or `mp3` formats. The default `copy run` stages include separation, score and effects.
Review `review.json` for omissions, identity checks, unresolved tuning and roles, and the
required listening review. Vocal notation remains unsupported in this workflow.

A default local run cannot submit new paid jobs. OpenAI processing requires `--allow-paid`
and a positive `--budget`. New MVSep jobs require a separate explicit job allowance. Saved,
identifiable remote jobs can be collected without a new submission allowance. ZIP delivery,
verified lossless storage and MP3 recovery retain the recorded input and output identities.

## Tools and verification

| Location | Responsibilities |
| --- | --- |
| `musiccopy/workflow.py` | Source preparation and resumable workflow with duration checks and delivery |
| `musiccopy/separation/` | Compatibility imports for the shared stem-analysis workflows |
| `musiccopy/transcription/` | Local analysis, transcription, engraving and experimental TabCNN |
| `musiccopy/verification/` | Score checks, calibration and holdout evaluator, test supervisor |
| `tests/legacy/` | Music Copy regression tests |

Use `studio separation` for plan checks, status, launch, execution, or validation. See
[TabCNN](tabcnn-pilot.md) for its model and usage. Use `studio verify` for the frozen score
comparison and `studio supervise` for the [supervisor workflow](test-supervisor.md).
The compatibility commands `./mcopy`, `./run-mvsep.command`, and the existing
`scripts/*.py` paths remain available. When running a Python module directly, invoke its
canonical dotted path from the checkout with the appropriate Music Copy interpreter.

Run `make check` from Rearrange to include the Music Copy regression tests. Set
`MUSICCOPY_TEST_NATIVE_SANDBOX=1` on native macOS to exercise the sandboxed verification tests.
The optional LilyPond tests use the compiler under the assets root.
