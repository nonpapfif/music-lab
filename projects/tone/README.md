# Tone

ToneDesk builds presets and rehearsal sets for Quad Cortex, Mantra, and MiniFreak V from local recordings or tone descriptions.

| Directory | Entry points |
| --- | --- |
| [tone-desk](tone-desk) | Recording analysis and song-set generation CLI |
| [quad-cortex](quad-cortex) | Device catalog, native chain recipes, Cortex Control and MIDI helper source |
| [mantra](mantra) | Mantra preset creation and read-back |
| [minifreak](minifreak/README.md) | MiniFreakLab CLI, preset tools, and previews |

## Run ToneDesk

Run these commands from the repository root on a Mac with Python 3.12 or later and uv.

```sh
uv sync --locked --project minifreak
./tone-desk/generate.command --help
./tone-desk/run-python tone-desk/studio.py --help
```

The studio CLI writes settings and reports locally. Build the optional native helpers with
`./quad-cortex/build-helpers.command`. This requires Apple's command-line tools and writes to
`quad-cortex/.build/` by default. MiniFreakLab runs independently from `minifreak/`.
The gear modules can also be called from Python.

```sh
PYTHONPATH="$PWD:$PWD/quad-cortex" python3 -c 'from qc_catalog import load_catalog; print(len(load_catalog()))'
preview_dir=$(mktemp -d)
PYTHONPATH="$PWD:$PWD/mantra" python3 - "$preview_dir" <<'PYTHON'
import sys
from pathlib import Path
from mantra_presets import save_vocal

print(save_vocal(Path(sys.argv[1]), "Preview", {"space": "room"}, 0.10))
PYTHON
```

## Local inputs and outputs

- `TONEDESK_MUSIC_DIR` defaults to the directory that contains this repository. Set it to your
  Music folder if the clone lives elsewhere. The KICK BACK profile refers to the original mix,
  separated stems, and Mantra bank within that folder. The Mantra and Nolly X presets and the
  MiniFreak V factory library and plugin are read from the installed macOS locations.
- Natural-language requests use a local Qwen2.5-7B-Instruct-4bit model. Provide the model at
  `tone-desk/.runtime/model-7b` and a Python environment with `mlx-lm` at
  `tone-desk/.runtime/venv` (tested with `mlx-lm` 0.29.1). From Terminal you may also set
  `TONEDESK_MODEL_DIR` and `TONEDESK_MODEL_PYTHON` to existing paths. An audio-only request
  runs without the model.
- Sets default to `tone-desk/sets/`. Set `TONEDESK_SETS_DIR` to select another output directory.
  Batch generation produces the cue data, guide, and preset bank.
- Set `TONEDESK_QC_CATALOG` to the path of your existing catalog if you want the optional
  spreadsheet links. The bundled device catalog includes the existing device matches and direct
  Neural DSP links.
- `TONEDESK_PYTHON` can select another interpreter with the dependencies from
  `minifreak/pyproject.toml`.

The MiniFreakLab tests for the measured tone protocol use the readable library at
`minifreak/outputs/readable-library-2026-11-09`. Reuse that artifact from an existing
MiniFreakLab installation to run those tests.

Generated sets, plugin presets, audio, model weights, local environments, and compiled helpers
are outside Git.

## Skills

The Quad Cortex, Mantra, and MiniFreak skills live in their canonical iCloud Skills directory
and are versioned together in a separate repository. The Quad Cortex lookup CLI reads the catalog
and guide snapshot bundled with that skill.

The repository uses English source and project documentation. ToneDesk report templates, Korean
tone examples, and MiniFreak's language fixtures retain their existing Korean text as runtime
assets.
