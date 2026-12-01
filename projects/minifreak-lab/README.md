# MiniFreakLab

Inspect, edit, and render MiniFreak V patches. Match an aligned synth recording and performance
MIDI against editable candidates. The patch CLI runs on demand.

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
origin. [CLI usage](usage.md) covers duration, search options, and read-back.

## Verify locally

```sh
uv run --locked --offline ruff check minifreak_lab tests
uv run --locked --offline mypy --explicit-package-bases minifreak_lab tests
uv run --locked --offline python -m unittest discover
```

The integration tests use the installed plugin and factory presets. Follow
[Regenerate the local library](usage.md#regenerate-the-local-library) to make an editable JSON
library and a settings map.

For a repeatability check, rerun an archived phrase with the recorded MIDI, input WAV,
factory list, and search settings. Compare the saved preset bytes and check the fresh reload
measurements before listening.
