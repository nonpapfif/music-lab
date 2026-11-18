# Tone

ToneDesk builds presets and rehearsal sets for Quad Cortex, Mantra, and MiniFreak V from local recordings or tone descriptions.

| Directory | Entry points |
| --- | --- |
| [tone-desk](tone-desk) | macOS app, recording analysis, and song sets |
| [quad-cortex](quad-cortex) | [Standalone Tone Maker](quad-cortex/Quad%20Cortex%20Tone%20Maker.html), native chain recipes, Cortex Control and MIDI helpers |
| [mantra](mantra) | Mantra preset creation and read-back |
| [minifreak](minifreak/README.md) | MiniFreakLab CLI, preset tools, and previews |

## Run ToneDesk

Run these commands from the repository root on a Mac with Python 3.12 or later, Tk, and uv.

```sh
uv sync --locked --project minifreak
./quad-cortex/build-helpers.command
open tone-desk/ToneDesk.app
./tone-desk/Generate.command --help
./tone-desk/run-python tone-desk/studio.py --help
```

The app opens from Finder after setup. The helper build requires Apple's command-line tools.
Cortex Control automation uses macOS Accessibility and Screen Recording permissions. MIDI recall
uses the connected Quad Cortex. The desktop app attempts a hardware write when generating a QC
preset. The studio CLI writes the settings and report locally.

Open the standalone Tone Maker directly in a browser. MiniFreakLab runs independently from
`minifreak/`, as described in its README. The other gear modules can be called from Python without
opening ToneDesk.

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
- Sets default to `tone-desk/Sets/`. Set `TONEDESK_SETS_DIR` to your existing Sets directory
  to open saved work and use the KICK BACK cue window. The full cue view expects
  `KICK BACK/effects.json`, `KICK BACK/Guide.md`, and `KICK BACK/QC/Quad Cortex Settings.md`.
  Batch generation produces the cue data, guide, and preset bank.
- Set `TONEDESK_QC_CATALOG` to the path of your existing catalog if you want the optional
  spreadsheet links. The bundled device catalog includes the existing device matches and direct
  Neural DSP links.
- `TONEDESK_PYTHON` can select another interpreter with the dependencies from
  `minifreak/pyproject.toml`.

The MiniFreakLab tests for the measured tone protocol use the readable library at
`minifreak/outputs/readable-library-2026-11-09`. Reuse that artifact from an existing
MiniFreakLab installation to run those tests.

Set environment variables before launching `./tone-desk/ToneDesk.app/Contents/MacOS/ToneDesk`
from Terminal. Finder users can place local symlinks for `.runtime` and `Sets` at their default
paths. Generated sets, plugin presets, audio, model weights, local environments, and compiled
helpers are outside Git.

## Skills

The Quad Cortex, Mantra, and MiniFreak skills live in their canonical iCloud Skills directory
and are versioned together in a separate repository. To direct the Quad Cortex skill to the relocated
Tone Maker, pass its path to the skill's lookup command via `--html`.

The repository uses English source and project documentation. The Tone Maker, ToneDesk
translations and report templates, Korean tone examples, and MiniFreak's language fixtures
retain their existing Korean text as runtime assets.
