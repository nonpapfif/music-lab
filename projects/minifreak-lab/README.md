# MiniFreakLab

Inspect, edit, and render MiniFreak V patches. Match an aligned synth recording and performance
MIDI against editable candidates. The project also preserves the source of local listening and
blind trials. The patch CLI runs on demand. The continuous blind experiment has an existing
macOS deployment, currently stopped with restart state preserved.

## Inspect a preset or match a phrase

Run from this project root using macOS, uv, Python 3.12, and the installed MiniFreak V VST3 and
factory library. The project lock uses Pedalboard 0.9.22. The matcher compares 48 kHz render
features and opens its saved candidate patches on fresh plugin instances.

```sh
uv sync --locked
uv run --locked python -m minifreak_lab inspect Nioukoto
uv run --locked python -m minifreak_lab.matcher reference.wav performance.mid \
  outputs/my-match --cache outputs/render-cache
```

`minifreak_lab.matcher` writes the ranking, separate editable A/B presets, candidate WAVs,
and reload checks to `outputs/my-match`. Check `manifest.json` for match status and evidence.
Use a fresh output path when rerunning. Save the input WAV and matching MIDI at the same timeline
origin. [CLI usage](usage.md) covers duration, search options, read-back, and the local calibration.

`studio_presets.py` exports `build_synth` and `save_synth` for the arrangement tone-set CLI.
It uses `tone_common.py` from the sibling Quad Cortex Tone project. The phrase matcher itself
uses the local MiniFreak modules.

## Experiment source and resume point

[Experiment sources and recovery](experiments/README.md) identifies the current controller,
immutable deployment, result locations and historical run directories. Historical source is
stored beside a run identifier so paths can be compared against the original evidence.
The next milestone is a completed generation. Use its frozen manifest to check the required
cases and the recorded promotion decision.

## Verify locally

```sh
uv run --locked --offline ruff check minifreak_lab tests tools/tone_supervisor.py studio_presets.py
MYPYPATH=../quad-cortex-tone uv run --locked --offline mypy --explicit-package-bases \
  minifreak_lab tests tools/tone_supervisor.py studio_presets.py
uv run --locked --offline python -m unittest discover
```

The tests use the installed plugin and the generated readable-preset library. Reuse the existing
library by setting `MINIFREAK_READABLE_LIBRARY` to
`$HOME/Music/minifreak-lab/outputs/readable-library-2026-11-09` before running the Python tests.
Without that setting, the CLI reads `outputs/readable-library-2026-11-09` in this checkout.
To recreate the library, follow [Regenerate the local library](usage.md#regenerate-the-local-library).

For a repeatability check, rerun an archived phrase with the recorded MIDI, input WAV,
factory list, and search settings. Compare the saved preset bytes and check the fresh reload
measurements before listening.

## Docker file inspection

```sh
docker build -t minifreak-lab:local .
docker run --rm --network none -v "/absolute/path/to/exports:/inputs:ro" \
  minifreak-lab:local -c 'from pathlib import Path; from minifreak_lab.presets import read_preset; p = read_preset(Path("/inputs/native-preset")); print(p.name, len(p.values))'
```

Docker includes the native Arturia preset reader and Standard MIDI File reader `match_midi.read_midi`.
Use a supported native preset (such as the installed `Nioukoto` file) or a compatible VST3 preset.
The preset reader accepts the native state inside supported preset files.
The command prints the preset name and parameter count. The installed Arturia plugin and
factory library stay on the Mac. Patch rendering, fitting from render audio and the continuous
experiment use the host commands above.


## Local learning and monitoring

Keep the frozen run stopped. Obtain new independent evaluation targets before considering formal promotion; synthetic rounds can only improve the offline model.
The original LaunchAgent observation and bank ledger report execution and progress separately. The [music dashboard](http://127.0.0.1:3000/d/music-projects) shows the observation scope.
See the [local evaluation plan](</Users/elsholtzia/Projects/Project Index/Projects/music-local-learning.md>) for the acceptance criteria.
