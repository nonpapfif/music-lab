# MiniFreakLab

Inspect installed MiniFreak V presets, compare controlled renders, and build editable tone drafts.
The tools read the local Arturia library and write generated files to a separate output directory.

## Setup

Use macOS, Python 3.12, uv, and an installed and activated Arturia MiniFreak V VST3.
Local validation used MiniFreak V 4.0.2.6369 and Pedalboard 0.9.22.
The parser uses the preset and parameter formats observed in that installation.
Other versions need separate validation.

```sh
uv sync --locked
uv run python -m minifreak_lab --help
uv run python -m minifreak_lab inspect Nioukoto
uv run python -m minifreak_lab build recipes/warm-pad.json --out outputs/my-pad
```

Use a new output path for each build. The draft includes a VST3 state, a WAV preview, and a report
with the source hash, requested changes, and reload checks. Recipe values are normalized preset
values from 0 to 1. Listening approval is a separate step.

## Generate a tone from a description

From the project root, use the measured local run and a new output path.

```sh
uv run python -m minifreak_lab.tone generate \
  --plan outputs/tone-run-20261108t172550z/plan/plan.json \
  --calibration outputs/tone-run-20261108t172550z/calibration.json \
  --prompt 'dark bass' \
  --out outputs/my-dark-bass
```

The calibration files are local. To create them on a fresh checkout, regenerate the library
below and follow the [supervisor guide](documentation/tone-supervisor.md).
The [tone guide](documentation/natural-language-tone.md) lists the supported directions,
parser limits, and sample outputs.

## Regenerate the local library

```sh
uv run python -m minifreak_lab.audit --out outputs/factory-audit-2026-11-09
uv run python -m minifreak_lab.exchange convert \
  --audit outputs/factory-audit-2026-11-09 \
  --out outputs/readable-library-2026-11-09
uv run python -m minifreak_lab.space build \
  outputs/readable-library-2026-11-09 --out outputs/preset-map-2026-11-09
```

The audit validates the factory presets against the installed plugin. The converter produces
editable JSON with local template references. The map compares settings and opens locally in a
browser. See the [audit record](documentation/factory-audit-2026-11-09.md) and the
[JSON and distance guide](documentation/readable-presets-and-distances.md).

## Validation

```sh
uv run ruff check minifreak_lab tests tools/tone_supervisor.py
uv run mypy --explicit-package-bases minifreak_lab tests tools/tone_supervisor.py
uv run python -m unittest discover -s tests -v
```

The integration suite uses the installed Arturia library and plugin. The tone tests also use the
locally generated readable library shown above. See [validation history](documentation/validation.md) for
the scope of each check.

## Repository contents

Keep proprietary factory presets, Arturia parameter resources, generated WAV and preset files,
local environments, and experiment runs outside Git. Store generated files under `outputs/`.
Repository prose is English. Three JSON assets contain literal Korean as functional parser
data. Their scope is documented in the [tone guide](documentation/natural-language-tone.md).

See the [learning guide](documentation/learning-guide.md) for listening exercises and the
[automation research notes](documentation/automation-research.md) for the boundaries of the public MIDI
and preset-management interfaces.
