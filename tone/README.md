# Tone

Use this Music Lab component for MiniFreak patches and matching, Mantra presets and
measurements, Neural DSP preset editing, and native Quad Cortex chains. Each task runs on
demand from `tone/`.

## MiniFreak patches and matching

See the [MiniFreak CLI reference](usage.md) to inspect, edit, and render patches with macOS,
Python 3.12, uv, the installed MiniFreak V VST3, and the factory library. The locked
environment uses Pedalboard 0.9.22.

```sh
uv sync --locked --python 3.12
uv run --locked python -m minifreak_lab inspect Nioukoto
uv run --locked python -m minifreak_lab.matcher reference.wav performance.mid \
  outputs/my-match --cache outputs/render-cache
```

The matcher compares 48 kHz render features and opens saved candidates on fresh plugin instances.
Check `outputs/my-match/manifest.json` for the ranking and reload evidence. The run also saves
editable A/B presets and candidate WAVs. Use the same timeline origin for the WAV and MIDI and
a fresh output directory on every run. For a repeatability check, rerun an archived phrase with
the recorded WAV, MIDI, factory list, and search settings. Compare preset bytes and fresh reload
measurements before listening.

### Offline matcher reload experiment

Use a disposable output directory on external storage for repeated plugin measurements.
The real-render evaluation samples distinct saved settings, excludes its historical tuning
presets, saves raw WAVs, and applies a six-step preset-volume change to a separate copy.

```sh
uv run --locked --offline python -m scripts.evaluate_minifreak_reload \
  /path/to/saved-presets /path/to/performance.mid /path/to/new-experiment \
  --limit 96 --seed 20261203 --workers 1
uv run --locked --offline python -m scripts.evaluate_minifreak_reload \
  /path/to/saved-presets /path/to/performance.mid /path/to/new-experiment \
  --metrics-only
```

The first command records the selected hashes and per-preset receipts. The second prints
matched ordered-group results and a partition-based sensitivity analysis. The latter
is not an independent set of plugin renders. Silent, clipped and failed groups are
retained in the receipts rather than counted as acoustic-rule decisions.

## Mantra presets

The builder and codec use the Python 3.12 standard library. The builder starts from a binary
Mantra preset, even when the filename ends in `.xml`, and applies the
[codec's save rules](#neural-dsp-preset-editing). The example reads back `true 0.18`.

```sh
work=$(mktemp -d)
python3.12 - "/Library/Audio/Presets/Neural DSP/Mantra/Default.xml" "$work/Room Preview.xml" <<'PY'
import sys
from pathlib import Path

from mantra_presets import build_mantra
from neural_preset import load

source, target = map(Path, sys.argv[1:])
build_mantra(source, target, {"reverbActive": "true", "reverbAmountMain": "0.18"})
preset = load(target, "mantra")
print(preset.field("reverbActive")[1], preset.field("reverbAmountMain")[1])
PY
```

Pitch intervals inferred from separated stems are candidates. Harmonies and Doubler settings
are suggestions for recreating the vocal parts.

## Vocal FX analysis

The on-demand `vocal_fx` CLI measures a bounded excerpt of an existing vocal stem. It keeps
the left/right relationship, fits decay after vocal offsets, measures coherent echoes, estimates
F0 and side/lead pitch intervals, and summarizes dynamics and spectral balance. FFmpeg and
the existing Tone NumPy environment are sufficient for inference.

```sh
work=$(mktemp -d)
uv run --locked python -m vocal_fx /path/to/vocals.flac "$work/estimate.json" \
  --start 51.8 --duration 14.5 --bpm 120 \
  --calibration /Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/calibration.json
python3.12 -c 'import json, sys; from pathlib import Path; from mantra_presets import build_mantra; build_mantra(Path(sys.argv[1]), Path(sys.argv[2]), json.load(open(sys.argv[3]))["mantra_fields"])' \
  "/Library/Audio/Presets/Neural DSP/Mantra/Default.xml" "$work/Candidate.xml" "$work/estimate.json"
```

Use a new output JSON and preset path. Without `--calibration`, the command uses the limited
signal-only baseline, not the validated calibrated estimator. The external calibration is generated
by the [benchmark recipe](documentation/vocal-fx-analysis.md); it is not downloaded automatically.
The report includes measurements, per-effect candidate presence, parameter estimates and their
methods, source and calibration hashes, and a `mantra_fields` dictionary accepted by
`build_mantra`. A prior-based estimate is a starting setting rather than an identified knob.
Use `--bpm` only with a known tempo; the nearest note value is reported separately from free delay
time. A supplied `--key` is a known Major tonic (C=0) and permits a scale-based harmony candidate.
The builder translates the C-based tonic into Mantra's A-based stored key and synchronizes
the global scale with the current-version custom-scale mirror; the legacy single-scale
layout remains supported.

The candidate uses Hall, Analog Delay, Chorus, Tube compression and a fixed high shelf as
approximation families. It is not a reconstruction of the original mixing session. A recording
with natural backing vocals, instrument leakage or room reverb may produce similar measurements.
The source-only inverse problem is especially ambiguous for pitch correction strength,
compression, EQ and saturation. Audition the result on a mono lead and check output level,
including the template's retained limiter. Human listening remains pending.

The reviewed schema-3 calibration corrects the AU high-shelf render flags and uses joint
chromatic/scale interval hypotheses. Effect-presence macro-F1 is 0.685 on 168 held-out
renders; delay-time MAE is 19.8 ms. On a fresh 64-clip singer-disjoint harmony challenge,
exact mode-plus-interval accuracy rose from 0.484 to 0.859 and mode accuracy from 0.750
to 0.859 versus the original calibration. On 32 newly separated challenge clips, exact
mode-plus-interval accuracy rose from 0.469 to 0.844. Direction accuracy remained 1.0.
These results
do not establish exact studio settings; see the benchmark recipe and external report.

## Mantra measurements

Use macOS, Apple's command-line tools, the installed Mantra Audio Unit, and the optional
`measurements` group. The Swift host opens the AU and renders stereo output from synthetic
mono samples and optional MIDI.

```sh
work=$(mktemp -d)
uv run --locked --group measurements python scripts/measure_fx.py "$work/fx" \
  --group 0 --workers 1 --repeats 1
uv run --locked --group measurements python scripts/measure_rate.py "$work/fx/host" "$work/fx-rates.csv"
```

The FX smoke probe runs the three Harmonies Level conditions and writes `raw.csv` and
`fx-sweep.csv`. Omit `--group 0` from the script arguments for the full matrix and the A/B WAV
with cues. The free-running modulation run uses the compiled host and writes 27 measurements
to a separate CSV. Keep results outside Git. The
[measurement notes](documentation/fx-measurements.md) explain the historical setup and limits.

## Neural DSP preset editing

`neural_preset.py` reads and edits binary preset trees with the Python 3.12 standard library.
This example edits a unique `gain` field in a Nolly X preset and reads back `0.75`.

```sh
python3.12 - /path/to/source.preset /path/to/output.preset <<'PY'
import sys
from pathlib import Path

from neural_preset import load, write_preset

source, target = map(Path, sys.argv[1:])
write_preset(load(source, "nolly-x"), target, {"gain": "0.75"})
print(load(target, "nolly-x").field("gain")[1])
PY
```

The codec rejects destinations that name the source, including links to it. It writes and
validates a temporary file in the destination directory, then atomically replaces the target
while preserving existing permission bits. The replacement omits the old file's explicit ACLs
and extended attributes. Hard links continue to point to the old file. For an output symlink,
the codec keeps the link and replaces its existing referent. It rejects dangling output symlinks.
The destination directory must allow creating the temporary file and replacing the target.
For repeated field names, a tag-qualified name such as `voicePair1.voice1Interval` selects
exactly one matching tag/field. A literal field name still takes precedence, and ambiguous
plain or qualified matches are rejected.

## Quad Cortex native automation

The [Quad Cortex tools](usage.md#quad-cortex) plan native chains and validate reports
with Python 3.12. A native Quad Cortex preset is not a plugin-compatible preset file.
The macOS helper contains the Cortex Control chain-building and guarded Save As preparation.
Native apply requires the verified Cortex Control 4.1.0 Save As layout, an independent
vacancy color check, and one selected destination border. The standalone MIDI helper recalls
explicitly selected presets and optionally scenes. Banks 1–6 require a separate explicit
`--allow-bank N` for each bank. Multiple online Quad Cortex MIDI destinations are refused
unless an explicitly identified `--midi-uid UID` selects exactly one of the
exact-named Quad Cortex endpoints. Unreadable endpoint identity also stops the operation. The driver rechecks the Save As image
and AX identities within a strict 200 ms capture-age limit before handing the open dialog
to the user. The final save is manual; the report remains hardware-unverified.

For an offline smoke check, build both helpers with Apple command-line tools and create
a generated report. No device or Cortex Control access is needed for these commands.

```sh
work=$(mktemp -d)
./quad_cortex/build-helpers.command "$work/helpers"
python3.12 -m quad_cortex.qc_control plan "$work/chain"
"$work/helpers/cortex-driver" --validate "$work/chain/Generation.json" \
  --safety-protocol user-save-v1 --slot 7H --verify-via 7G
"$work/helpers/qc-recall" 7H --bank-scheme standard-8 --validate
```

The report should include Brit 2203 and the Zila Fatboy cabinet. The 632-entry catalog
includes official device data and 503 entries with fields matched from a private
spreadsheet. Both possible physical reference addresses (standard 7A and standard 4A,
which displays as 7A in top-row PRESET Hybrid) require literal `--allow-reference 7A`.
Only the standard eight-slot bank scheme is supported. No implicit destinations are
supported. Apply also requires an explicitly named, different verification slot.
Read the usage guide before operating the device. The supervised 2026-12-02 investigation
confirmed standard-8 MIDI addressing and scene selection using a one-off sender. The new helper
and its first actual save/reload still require supervised hardware validation; sound and level
remain unverified.

## Verify

```sh
uv run --locked --offline ruff check .
uv run --locked --offline mypy --explicit-package-bases .
uv run --locked --offline python -m unittest discover -v
```

The full suite includes MiniFreak integration checks that require the installed Arturia factory
library and MiniFreak V. The Mantra and Neural DSP tests verify synthetic preset bytes without
running an Audio Unit. Quad Cortex tests build the native helpers and run offline argument
validation; they never access the app or send MIDI. See
[MiniFreak validation history](documentation/validation.md) for prior checks and the [library regeneration commands](usage.md#regenerate-the-local-library).
