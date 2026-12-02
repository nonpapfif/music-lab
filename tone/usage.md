# MiniFreak CLI reference

Inspect installed MiniFreak V presets, compare controlled renders, and build editable tone drafts.
The tools read the local Arturia library and write generated files to a separate output directory.

## Setup

Run from `tone/` with macOS, Python 3.12, uv, and an installed and activated Arturia MiniFreak V VST3.
Local validation used MiniFreak V 4.0.2.6369 and Pedalboard 0.9.22.
The parser uses the preset and parameter formats observed in that installation.
Other versions need separate validation.

```sh
uv sync --locked --python 3.12
uv run python -m minifreak_lab --help
uv run python -m minifreak_lab inspect Nioukoto
uv run python -m minifreak_lab build recipes/warm-pad.json --out outputs/my-pad
```

Use a new output path for each build. The draft includes a VST3 state, a WAV preview, and a report
with the source hash, requested changes, and reload checks. Recipe values are normalized preset
values from 0 to 1. Listening approval is a separate step.

For file inspection, `minifreak_lab.presets.read_preset` reads native Arturia files and native
state in compatible VST3 presets. `minifreak_lab.match_midi.read_midi` reads Standard MIDI Files.
These two readers work with the Python standard library.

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
  and cached attempts. Factory ranking and A/B verification use separate render counts.
  A larger budget tests more engine choices. The manifest lists choices that were scored,
  choices that produced no usable score, and choices the budget did not reach.
- `A.wav` and `B.wav` are raw float WAVs from fresh preset reloads. The settings JSONs retain
  the normalized readback and requested edits. Every factory and tuning score uses audio from
  a fresh instance opened from the corresponding saved preset bytes. `reloads/` contains
  the search WAV and additional fresh reloads. A/B verification adds four uncached renders to
  each search candidate before saving and five fresh reloads afterward, for 18 additional
  renders. It averages the 10 timbre distances within each group of five, then averages those
  two means. The gap is the mean of the 25 distances between groups minus that within-group
  average. The gap passes at or below the greater of 0.005 and half the within-group average.
  The score can miss small sound changes in presets that vary a lot between renders. Every
  render's settings are still checked. Each reload's raw RMS is compared to the median pre-save
  RMS in dB. The allowed difference is the greater of 0.1 dB and 1.25 times the largest
  within-group RMS difference. The median level shift between groups must also be at most the
  greater of 0.1 dB and three times the median of all 20 within-group RMS differences. Small
  level changes can be missed in presets that vary a lot. The manifest records the four extra
  pre-save renders without saving their WAVs.
- Verification repeats report and check `raw_peak` over every rendered sample, including an
  extra frame at the end. Distances and RMS use the aligned timeline. Search candidates,
  including `pre_save`, and the reference's `raw_peak` report the aligned peak. The reference's
  `original_peak` covers the entire input file before resampling or alignment.
- `blind/01.wav` is the reference. `blind/02.wav` and `blind/03.wav` are shuffled A/B copies
  matched by RMS for listening. The answer key is beside the folder. Use `--blind-seed` to
  reproduce the shuffle across runs.
- `manifest.json` records input and preset hashes, trial edits and outcomes, scores, settings
  bounds, skipped presets, render counts, and timing. Format `minifreak-lab.match.v2` records
  `reload_distance_gap` and `reload_distance_gap_limit` in place of the v1 distance limit.
  Verification counts and render time include each render attempt even if a later file write
  fails. Verification render time excludes file writes and feature measurement.
  The comparison reports insufficient evidence of improvement when B stays at the baseline,
  A/B reload ranges overlap, or reload validation fails.

In a limited test with Daft Lead, Nioukoto, Celestial, and Ekol references, nine of ten matches
passed, and the Celestial-source match passed settings and gap checks but failed RMS (likely a
false failure given its usual 2–3 dB variation, with no listening check). Across separate plugin
runs, the worst false failure rate on unchanged saves was about 5% (Nioukoto), and the RMS check
caught 99% of 3 dB drops in the worst preset (Celestial) and every tested 6 dB drop. A single
quiet reload out of five almost always went undetected because it widened the limit, and looser
limits only slightly reduced false failures while missing many more 3 dB drops, so the limits
stay. Variation mostly follows render order, so repeating a match can produce nearly the same
audio and repeat the same false failure.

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

Use the [component verification commands](README.md#verify). The integration suite uses the
installed Arturia library and plugin. See [validation history](documentation/validation.md)
for the scope of each check.

## Repository contents

Keep proprietary factory presets, Arturia parameter resources, generated WAV and preset files,
and local environments outside Git. Store generated files under `outputs/`.

See the [learning guide](documentation/learning-guide.md) for listening exercises and the
[automation research notes](documentation/automation-research.md) for the boundaries of the public MIDI
and preset-management interfaces.

## Quad Cortex

### Setup and offline commands

Run from `tone/` with Python 3.12. The Python tools use only the standard library and
the bundled catalog (the 2026-11-18 archive). Its 632 device entries include official
device data; 503 carry fields matched from a private spreadsheet. The native helper
build requires macOS and Xcode command-line tools.

```sh
./quad_cortex/build-helpers.command
python3.12 -m quad_cortex.qc_control --help
python3.12 -m quad_cortex.qc_control plan outputs/qc-crunch --name Crunch --gain medium
./quad_cortex/.build/cortex-driver --help
./quad_cortex/.build/cortex-driver --validate outputs/qc-crunch/Generation.json \
  --safety-protocol vacancy-v1 --slot 2F --verify-via 2G
./quad_cortex/.build/qc-recall --help
./quad_cortex/.build/qc-recall 2F --bank-scheme standard-8 --validate
```

Use a fresh output directory when planning. The planner writes `Generation.json` and
`Quad Cortex Settings.md`. The settings are proposed knob positions, not verified native
parameter ranges. The original `qc_recipes.guitar_chains` function accepts explicit
tone directions, audio features, and an optional song profile. For Nolly X plugin presets,
`qc_recipes.build_nolly` uses the shared `neural_preset.py` codec instead of copying it.

The native driver checks report structure, explicit slot arguments, minimum four-character
device names, and whether the one-decimal wire value fits the readback tolerance before
opening the app. `--validate` checks apply readiness offline; it does not apply the report
or prove the UI mode or occupancy. The driver requires the exact
`--safety-protocol vacancy-v1` option; stale helper binaries reject that option.
The recall helper `--validate` prints the generated
MIDI packet's group, setlist, program and scene values using the same packet-building
path as real recall, without creating a MIDI client. To validate a saved driver JSON
result independently, use:

```sh
python3.12 -m quad_cortex.qc_control validate-result OUTPUT/Generation.json DRIVER-RESULT.json
```

Pass `--exit-code` with the original driver process exit code if it was nonzero.
This validates the result structure and reported settings, not audio or hardware independently.

### Local data

The default catalog and English setup template are in `quad_cortex/reference/qc-devices.json`
and `quad_cortex/qc-setup.json`. The template includes previously observed control labels.
For a private local template, set `QC_SETUP` to its absolute path (for example
`quad_cortex/qc-setup.local.json`). To use a different catalog, set `QC_CATALOG` to a file
with the same structure. A private historical KICK BACK preset record is used only when its
song profile is supplied without tone overrides. Set `QC_SAVED_PRESETS` to the local JSON or
place it at `quad_cortex/local-data/kick-back-presets.json`. The historical record is
available at `projects/quad-cortex-tone/reference/kick-back-presets.json` in the pre-compaction
Git tag. Do not treat the record as proof of the currently installed presets. Keep these
local overrides untracked.

### Hardware operations

Only run the following when the user specifies the exact destination and verification
slots. The examples are placeholders, not permission to use those slots.
Use the standard eight-slot bank scheme only. In My Presets, group 0, standard 7A
is PC 48 (zero-based); in four-slot top-row PRESET Hybrid it is displayed as 13A.
Hybrid 7A instead identifies PC 24 (standard 4A). Both physical addresses are protected
conservatively: standard 4A and 7A require the literal `--allow-reference 7A` flag,
whether a destination or verification slot. The flag does not choose a slot by itself
or bypass the empty-slot requirement. Hybrid, unknown and ambiguous bank layouts are
unsupported. See the [Cortex Control 1.2 manual, pp. 29–31](https://downloads.neuraldsp.com/file/cortex-control-installers/v_1.2.0/Cortex%20Control%20v1.2.0.pdf).
The driver and recall helper share an exclusive lock; do not operate another device tool
or change the app while a command is running.

The native apply path requires the connected USB Quad Cortex, Cortex Control, Accessibility,
Screen Recording, and input-posting permission on macOS. It targets My Presets with MIDI
channel 1 and expects a blank preset with In 1 to Multi Out. Connect exactly one Quad Cortex
MIDI destination. Disable Ignore duplicate PC in the device MIDI settings to permit verified
recall across banks. Use `--permissions` to inspect permissions, `--request-permissions`
to request them, and `--preflight` to check the connected app. `--snapshot` prints the
accessibility tree and `--ocr` prints recognized window text; neither saves a preset.

```sh
python3.12 -m quad_cortex.qc_control apply OUTPUT \
  --driver quad_cortex/.build/cortex-driver --slot 2F --verify-via 2G
```

Repeat `--slot` once per report asset, in report order. All slots must be distinct. The
verification slot must be different from every destination and should be a known saved preset.
The single-use flags `--driver`, `--verify-via`, and `--allow-reference` cannot be
repeated or abbreviated. The driver requires eight distinct A–H slot identifiers
from a single displayed bank before each PC, and requires the exact selected slot and
My Presets setlist from independent accessibility row state immediately before Return.
It never uses color proximity to prove selection, or the editable name and empty grid
to prove vacancy.

**Native apply is currently blocked by design.** The archived app evidence does not
establish an independent, non-editable vacancy indicator. The Python wrapper refuses
before launching any subprocess. The driver also stops before recall, grid editing
or saving when this evidence is missing. Read-only inspection on
the intended app version must establish the actual vacancy marker before enabling
the save path. A failed check can leave the Save As dialog open; close it manually.
The wrapper records the driver's result in `Generation.json` and sets `hardware_verified`
only for a matching verified result. Reports with prior saved, pending or uncertain
results cannot be reapplied; reconcile them without erasing the earlier receipts.
The wrapper holds the persistent sibling `.Generation.json.qc.lock` file exclusively
from report inspection through result replacement. A concurrent apply fails immediately;
do not delete the lock file while an operation might be running.
The driver can also be called directly using
`--report OUTPUT/Generation.json --safety-protocol vacancy-v1 --slot SLOT --verify-via SLOT`;
it prints its result JSON.

For preset recall alone, use the MIDI helper with the exact My Presets slot and optionally
a scene (A–H). This requires the device but not Cortex Control. Since the helper cannot
read the bank display mode, the caller must confirm the actual standard eight-slot
scheme and state it explicitly as `--bank-scheme standard-8`. Never use this assertion
in PRESET Hybrid or when the mode is unknown. For example:

```sh
./quad_cortex/.build/qc-recall 2F --bank-scheme standard-8
./quad_cortex/.build/qc-recall 2F --bank-scheme standard-8 --scene C
```

The MIDI helper sends bank select, program change, and optional scene CC 43 in order
([Neural DSP MIDI reference](https://neuraldsp.com/manual/quad-cortex)).
It cannot confirm the device readback. Scene timing, selection of empty slots, save
destination selection and reload need real-device validation. Check the selected preset,
scene and output level manually. Do not use the protected reference for an initial test.
