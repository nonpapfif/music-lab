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

## Match a recorded phrase

```sh
uv run python -m minifreak_lab.matcher reference.wav performance.mid \
  /Volumes/external/minifreak-matches/my-tone \
  --cache /Volumes/external/minifreak-matches/cache
```

Use a mono or stereo WAV containing one synth part and the MIDI performance that produced it.
The WAV must start at MIDI time zero, including any initial silence. Leave some audio after the
final note release. The matcher follows the WAV's length by default. To score a shorter horizon,
use `--tail-seconds` to set the time after the MIDI end. Shorten the MIDI clip's ending silence if
its end marker is later than the WAV. WAVs at other rates are resampled to 48 kHz for scoring.
MIDI tempo changes determine event timing. The offline host cannot send the DAW's transport tempo
to MiniFreak's tempo-synced effects or sequencers.

The default search samples up to 48 installed factory presets across categories. Use repeated
`--preset` options or `--factory-list` with a JSON array of names or paths to freeze the subset.
The score compares attack, release, residual tail, stereo image, and three spectral resolutions
on the same timeline. Lower scores indicate closer measurements. Gain differences are removed
for scoring. A mono recording omits the stereo component. Silent and full-scale renders
are excluded, and presets that require external audio are listed separately.

- `shortlist/` contains up to three raw WAVs from the closest usable candidates. If one or two
  survive, the existing candidates and verified A/B are saved with status `partial_shortlist`.
- `A.vstpreset` is the closest factory preset. The default `full` search renders changes to the
  engine, coarse and fine pitch, and level of each oscillator. It alternates slots and gives
  some priority to engines heard in higher-ranked factory renders. A probe can raise a muted
  oscillator's level to measure the proposed change.
- `B.vstpreset` retains the best measured patch. The search reserves trials for cutoff,
  resonance, the amp envelope, and available wet/time controls of one active effect. Mute probes
  select the effect. The saved patch keeps the effect's slot, algorithm, and mode. Use
  `--search-mode filter` to run the earlier filter, envelope, and FX search with the same budget.
- `--max-trials 24` is the default bound on B probes and tuning trials, including failed
  and cached attempts. Factory ranking and fresh A/B reloads use separate render counts.
  A larger budget tests more engine choices. The manifest lists choices that were scored,
  choices that produced no usable score, and choices the budget did not reach.
- `A.wav` and `B.wav` are raw float WAVs from fresh preset reloads. The settings JSONs retain
  the normalized readback and requested edits. Every factory and tuning score uses audio from
  a fresh instance opened from the corresponding saved preset bytes. `reloads/` contains
  the search WAV and additional fresh reloads. Validation compares timbre and raw RMS in dB
  with the variation observed across those reloads.
- `blind/01.wav` is the reference. `blind/02.wav` and `blind/03.wav` are shuffled A/B copies
  matched by RMS for listening. The answer key is beside the folder. Use `--blind-seed` to
  reproduce the shuffle across runs.
- `manifest.json` records input and preset hashes, trial edits and outcomes, scores, settings
  bounds, skipped presets, render counts, and timing. The comparison reports insufficient
  evidence of improvement when B stays at the baseline, A/B reload ranges overlap, or reload
  validation fails.

Use a new output directory when repeating a run. The reusable local cache keys raw renders by
preset hash, edits, MIDI hash, plugin build, renderer revision, and render settings. The matcher
reuses those renders and still validates both delivered presets on fresh plugin instances.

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
