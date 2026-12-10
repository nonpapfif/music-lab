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
For a mixed or residual-heavy reference, opt in with `--factory-ranking shared`.
For an aligned set of ten Mega53 separated outputs, `--factory-ranking separated --stem-map
stems.json` applies the frozen multi-stem ranker to factory retrieval. A stem map is required
for separated ranking and rejected with baseline or shared ranking. The original default,
fine search and reload validation scores are unchanged.
See the [retrieval benchmark](research/README.md).
Check `outputs/my-match/manifest.json` for the ranking and reload evidence. The run also saves
editable A/B presets and candidate WAVs. Use the same timeline origin for the WAV and MIDI and
a fresh output directory on every run. For a repeatability check, rerun an archived phrase with
the recorded WAV, MIDI, factory list, and search settings. Compare preset bytes and fresh reload
measurements before listening.

### Adaptive parameter refinement

For inverse tone matching, opt in to the tuning-selected, render-in-loop parameter search
after the existing factory retrieval stage:

```sh
uv run --locked python -m minifreak_lab.matcher reference.wav performance.mid \
  /Volumes/external/minifreak-matches/adaptive-preview \
  --cache /Volumes/external/minifreak-matches/cache --search-mode adaptive
```

Adaptive mode defaults to 72 candidate trials; the original full/filter default remains 24.
It screens legal oscillator, filter, ADSR, LFO, unison and active FX controls, combines
promising edits and revisits sensitive coordinates. It uses the balanced spectral/envelope
and cepstral metric, a repeat-render score floor, and independently reopened finalists.
Every scored candidate still uses the existing serialized-state render cache. The original
factory ranking and full PR42 reload validation of A/B remain unchanged. It never writes
back to the source preset.

On 30 new separated target stems from edited MiniFreak presets, mean distance to the
isolated ground-truth target improved from .23147 (retrieval only) and .23452 (legacy
full-24 refinement) to .20770 (adaptive-72). Both paired 95% delta intervals excluded zero.
Edited-axis error declined .37726 to .32246; LFO edited-axis error did not improve.
Mean per-case blind-proxy ratio was 1.031 with an inconclusive interval, despite lower
mean clean distance. This is not evidence of subjective preference for every patch.
The method is opt-in; the held-out comparison used baseline factory ranking, not the
other ranking options.

The same frozen policy also improved inverse matching on 16 independent non-MiniFreak
targets (eight Slakh synth stems and eight Surge XT recipes). Known-MIDI mean clean distance
was .29967 for retrieval, .28910 for the clean best among 44 usable default-bank factories,
and .24618 for refinement. With estimated MIDI, it was .31087, .29303 and .26290.
All four paired comparison intervals excluded zero; the Slakh-only comparison to the best
factory separately remained inconclusive. These are acoustic approximations, not recovered
parameters of the source synth. See the [render-in-loop benchmark](research/README.md) for
data and limits. Human preference, real-song validation and hardware transfer remain unverified.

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

**Correction (2026-12-04; [#43](../docs/accuracy-claims-corrections.md#pr-43)).**
The revised run (rather than mixed original and revised receipts) gives delay MAE
58.77 to 19.80 ms, RT60 MAE 1.509 to 0.509 s, and separated macro-F1 0.221 to
0.462 on 25 clips from two singers. The 168 clean renders represent four sustained-vowel
recordings. The revised eight-clip listening-model comparison is 0.163 versus analyzer
0.385, from saved model answers, not human listening. Harmony test settings recur in
tuning, so the joint gains establish transfer to those voices at tested settings, not
new effect recipes.

For separated vocal phrases, opt in to the frozen second-round Tune asset:
`/Volumes/external/music/experiments/accuracy-20261203/vocal-fx-2/calibration-tune-separated-v4.json`.
Use it explicitly as `--calibration`. Schema 4 applies only the Tune detector and
attack estimate over schema 3. All other effect estimates, thresholds, and harmony
decisions retain schema-3 behavior. The original signal-only and schema-3 paths
remain available.

On 72 held-out separated clips from eight singers, Tune F1 increased from 0 to 0.476
(5/16 positives, 31% recall; 0/56 false positives on this test only). Tune attack MAE decreased from 0.290 to 0.132.
Paired singer-bootstrap 95% improvement intervals were [0.222, 0.667] and
[0.125, 0.189]. The detector missed all eight weak/medium attacks and eleven
positives overall. Its evidence supports auditioning strong correction on
similar separated phrases. Use schema 3 for the earlier sustained-vowel domain.
False positives are singer-dependent: at 30-second analysis duration, one of six
earlier clean-phrase singers (vocadito_2) triggered Tune on 10 of 24 untuned clips,
and two of four earlier clean sustained-vowel singers triggered Tune on untuned clips.
The vocadito_2 false-positive rate after separation is unverified. Treat each
positive Tune detection as a candidate to audition.
The asset SHA-256 is recorded in the experiment's `REPORT.md`.
The corrected-key separated rerun retained the same Tune counts and attack MAE.
The corrected experimental known-key harmony joint result fell from 24/24 to
22/24, supporting retention of schema-3 harmony.

The full second-round and clean-only calibrations remain research artifacts.
The working EQ and harmony controls continue to use schema 3. See the
[second-round recipe](documentation/vocal-fx-analysis.md#second-round)
for the corrected AU root convention, experimental score tables, and replay commands.

With a confirmed Natural Minor key, use `--key 9 --key-mode minor` for A minor.
The supplied tonic and mode determine the preset scale for a diatonic candidate.
The `harmony_scale` estimate indicates chromatic (0) or diatonic (1).
The separate [multivoice harmony research](../studio/research/vocal-harmony.md)
uses singer-disjoint AU renders and actual preset readback (clean exact-preset
accuracy 0.134 to 0.446 on 112 held-out configurations). It does not replace
schema 3 because separated note metrics and single-stem recovery regressed.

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

## Recorded Quad Cortex reamp lookup

The read-only dataset loader in `quad_cortex/reamp_dataset.py` returns captured
audio for an exact played waveform and complete block readback. It does not model
the device or process arbitrary new DI. It verifies WAV metadata and SHA-256 on
read, and requires a matching receipt, safe standard-8 slot (8A onward), firmware,
Cortex Control version, calibrated latency, and master 50 for fresh measured
entries. The legacy manifest route defaults to In 1 -> Out 3. A separate manifest
may explicitly use USB 5 -> USB 3/4; its raw stereo recording and exact mono crop
must also match the receipt. Missing or ambiguous parameter combinations are not
interpolated. Historical complete-preset recordings are excluded from candidate
and exact lookup and require explicit test-only access.
An optional manifest timing-calibration receipt carries run-wide repeat status
into lookup results. A baseline delay does not establish sample-exact alignment
for every take when a later repeat shifts.

Prepare a new external experiment directory with the original DI exports and the
read-only Bank 7 evidence:

```sh
experiment=/path/to/new-experiment
mkdir -p "$experiment"
python -m research.qc_reamp_prepare "$experiment" \
  --di "$HOME/Music/Logic/Miyavi Tele DI - Reamp WAV" \
  --historical "/path/to/out3-no-utility-2026-11-29.iwVHfy"
python -m unittest tests.test_qc_reamp_dataset tests.test_qc_reamp_metrics -v
```

The preparation command copies the source files and verifies hashes and native
48 kHz mono samples. It emits the 20-stock-amp and 15-ported-amp measurement
plan, nine input variants, an initially empty fresh measurement manifest, and a
separate historical test-only manifest. It does not touch the device and cannot
establish parameter or sound equivalence. The offline AU render entry point is
`python -m research.qc_reamp_au MANIFEST REQUEST OUTPUT.wav`; it checks
every requested parameter and records all AU parameters before and after rendering.
The comparison utilities in `research/qc_reamp_metrics.py` measure bypass delay
and gain, level-matched log-band differences, short-time RMS envelope error and
single-tone harmonic distortion. See the external experiment report before using
the dataset.

The research-only Logic sweep modules use the external experiment's calibrated
project copy and prepared source, the live unsaved 9A scratch grid, and its held
`qc.lock`. They require an operator to verify routing, project and audio device
setup first. They do not recall or save presets. `qc_reamp_logic.py` records one
guarded take; `qc_reamp_run_nolly.py` and `qc_reamp_run_pcom.py` run explicit
amp-only comparison grids. `qc_reamp_run_stock.py` records an inspected amp and
cab with full ordered before/after readbacks and fixed microphone/filter settings.
They require the front Logic window's AXDocument to resolve to the supplied
project path, not just match its title. If the document readback is unavailable,
recording is refused. They stop on unexpected UI state, clipping, silence, or
readback mismatch. An uncertain Record action triggers a fresh document and
transport check before attempting Stop. PCOM calls require the exact family,
editor name, catalog plugin and AU amp/channel mapping. Digital dataset rows
bind the selected input hash, composite source hash, crop and duration to their
hashed receipts. Comparisons validate AU input, output hash and native mono
frame count before publishing. Lookup and comparison context retain run-wide
timing calibration and the latency reference rather than claiming per-take
delay measurements. Evidence and failures remain in the experiment directory.

```python
from pathlib import Path
from quad_cortex.reamp_dataset import ReampDataset

bank = ReampDataset(Path("/path/to/dataset-v1/manifest.json"))
for row in bank.candidates("P1-8s", "Brit 2203"):
    audio = bank.read(row.id)  # raw 48 kHz mono; no normalization
```

## Guitar stem effect candidates

Analyze a mono or stereo guitar estimate locally using the existing Tone runtime.
The command reads one 1–60 second window and emits JSON; no Quad Cortex connection
or preset write is involved.

```sh
uv run --locked python -m guitar_fx /path/to/guitar.flac --start 30 --duration 10 --bpm 105
```

For the measured candidate, pass a locally fitted model JSON explicitly:

```sh
experiment=/Volumes/external/music/experiments/accuracy-20261203/guitar-fx
uv run --locked python -m guitar_fx /path/to/guitar.flac --duration 10 \
  --bpm 105 --model "$experiment/guitar_fx_model.json"
```

The 2026-12-03 benchmark improved the ten-head mean balanced accuracy from 42.7% to
68.9% on 560 controlled held-out GuitarSet pickup renders (67.5% on the persisted WAVs,
versus 42.7% rules). It did not improve the AU
transfer score (73.4% rules versus 69.6% fitted) and separation reduced the fitted
score. The model is therefore opt-in and its real-stem output remains pending listening.
The signal-only rules are a diagnostic baseline, not a verified FX transcription.
Measurements include crest, spectral envelope and percentiles, side-energy fraction,
periodicity and echo recurrence. The candidate chain uses the native QC catalog and the
existing guitar recipe. Its block values require level-matched listening on the user's
instrument; they are not recovered plugin parameters. Supply recording BPM explicitly
to derive a potential delay subdivision.

The local benchmark in `research/guitar_fx_evaluate.py` renders published pickup recordings
through controlled settings with source-disjoint training, tuning and test data.
Use a separate experiment directory for datasets, render audio, model JSON and results:

```sh
experiment=/path/to/new/experiment
mkdir -p "$experiment"/{data,renders,logs}
python3 research/guitar_fx_data.py "$experiment/data/guitarset"
PYTHONPATH=. uv run --locked python research/guitar_fx_evaluate.py "$experiment"
PYTHONPATH=. uv run --locked python research/guitar_fx_evaluate.py "$experiment" --score-files
```

The data helper uses a pinned CC BY 4.0 GuitarSet pickup mirror; training, tuning and
test are disjoint by original player. The test metrics and item-level labels/predictions
are saved under the experiment directory. `--score-files` uses the frozen model and
persisted held-out WAVs, without fitting. See the experiment's `REPORT.md` for tolerances,
AU/BS Roformer/agy checks, limitations, and the four existing song-stem candidates.
The model JSON includes training features and fitted coefficients, so do not put it or
rendered audio in Git. No device control is implemented in this analyzer.

### Real-plugin and separated-domain benchmark

Round 2 uses the same player-disjoint GuitarSet sources, re-read at four seconds,
and actual Nolly X, Cory Wong X and Tim Henson X AU settings with exact readback
receipts. The five shared effect-presence heads have compatible labels across the
synthetic, AU and separated domains. The independently fitted subtype heads remain
hypotheses; an AU reverb switch does not supply a room/hall ground truth. Nominal
amp and cab dial probes do not imply a universal QC gain or physical cabinet setting.

The tuning-selected separation-trained RBF-capable model improved the common
five-head balanced recall on the 240 held-out real-plugin AU clips from 47.77% to
72.54%, and on 120 separated held-out clips from 46.06% to 70.04% (60 AU and
60 synthetic origins). Original comparable-label balanced recall increased from
64.81% to 76.46% on AU and 36.00% to 59.66% after separation. The experiment
retains four predeclared alternatives and the frozen Round-1 comparison.
Exact numeric/subtype parameters are still uncertain, including delay-time accuracy.
The opt-in artifact is:

```sh
experiment=/Volumes/external/music/experiments/accuracy-20261203/guitar-fx
uv run --locked python -m guitar_fx /path/to/guitar.flac --model "$experiment/round2/models/selected-model.json"
```

The version-2 fitted-model format supports presence gating and optional nonlinear
ridge heads. The old version-1 artifact remains supported. The CLI uses the saved
model's benchmark window when no duration is specified; a different window is flagged.
Nothing applies presets or changes the default separation route.

The experiment uses the established external experiment root and installed runtime:

```sh
experiment=/Volumes/external/music/experiments/accuracy-20261203/guitar-fx
for plugin in Nolly 'Cory Wong' 'Tim Henson'; do
  PYTHONPATH=. uv run --locked python research/guitar_fx_round2_data.py "$experiment" --plugin "$plugin"
done
PYTHONPATH=. uv run --locked python research/guitar_fx_round2_data.py "$experiment" \
  --backing /path/to/slakh-test-excerpts
export MCOPY_ASSETS_ROOT="$HOME/Projects/music/music-lab/studio"
PYTHONPATH=. uv run --locked python research/run_guitar_fx_separation.py "$experiment"
PYTHONPATH=. uv run --locked python research/guitar_fx_round2_data.py "$experiment" --collect-separated
PYTHONPATH=. uv run --locked python research/guitar_fx_round2_fit.py "$experiment"
```

The separator command requires the shared queue/lock to permit this worker and
respects queued turns; it may return 75 when another worker is reserved or waiting.
Only an explicitly supervisor-granted multi-batch turn permits `--exclusive-window`;
that option still keeps the 60-minute lock limit and requeues pending work.
Resume pending batches only when authorized by the queue. The 280 prepared mix
windows have disjoint player and backing-track splits. All receipts, rendered audio,
fitted models and per-domain scored items remain in `round2/` outside Git.
The two-domain `--no-sep` ablation is a separate comparison, not a substitute for
the measured separated-domain benchmark.

### Detailed delay, modulation and gain candidates (opt-in)

Round 3 adds a targeted estimator to the established four-second v2 artifact:
whitened autocorrelation and cepstral recurrence for delay, modulation spectra
and harmonic/nonlinear features. The frozen first-wave model was selected only
on the existing tuning players, including actual separated training stems and
short-note augmentation. No defaults or device actions change.

```sh
experiment=/Volumes/external/music/experiments/accuracy-20261203/guitar-fx-3
uv run --locked python -m guitar_fx /path/to/guitar.flac --bpm 120 \
  --model "$experiment/selected-model.json"
```

The first wave improves delay within 30 ms on the 120 separated clips from
9.5% to 64.3% of labelled delay examples, and the correct subdivision with
delay presence from 6.5% to 41.9%. It improves exact four-family agreement on
72 IDMT guitar notes (23.6% to 40.3%) and 195 independently recorded EGFxSet
hardware-effect notes (3.1% to 5.6%). AU delay tolerance improves from 10.8%
to 54.2%, but mean absolute error worsens because of large outliers. Real
modulation rate and nominal gain remain unreliable; hardware class accuracy
is still low. The reported nominal amp-gain fraction is a fitted AU control
coordinate, not a recovered physical or QC knob. It is kept separate from the
QC starting chain. All candidates remain pending user listening.

The reusable benchmark reads the prior frozen splits and writes only to a new
experiment directory. Obtain the IDMT outer archive from
[Zenodo](https://zenodo.org/records/7544032) under CC BY-NC-ND 4.0 (evaluation
only) and extract its nested `Gitarre monophon.zip`. The
[EGFxSet](https://zenodo.org/records/7044411) helper reads a deterministic
subset directly from official ZIP byte ranges and verifies each member's CRC.
Keep both datasets, generated audio, model JSON, and scores outside Git.

```sh
prior=/Volumes/external/music/experiments/accuracy-20261203/guitar-fx
experiment=/path/to/new/experiment
mkdir -p "$experiment"
uv run --locked python -m research.guitar_fx_real_data "$experiment/data/egfx/official"
uv run --locked python -m research.guitar_fx_real_data "$experiment/data/idmt/sample" \
  --idmt-archive "/path/to/Gitarre monophon.zip"
uv run --locked python -m research.guitar_fx_round3 "$experiment" "$prior" fit
uv run --locked python -m research.guitar_fx_round3 "$experiment" "$prior" test
uv run --locked python -m research.guitar_fx_real_evaluate "$experiment" "$prior" \
  "$experiment/data/egfx/official/manifest.json" egfx
uv run --locked python -m research.guitar_fx_real_evaluate "$experiment" "$prior" \
  "$experiment/data/idmt/sample/manifest.json" idmt
```

The separate fresh AU-setting grid reuses the same disjoint player splits,
but independently renders new readback-verified configurations. Run train,
tune, fit, then test and score in that order. Installed AUs are used offline.

```sh
for stage in train tune fit test score; do
  uv run --locked python -m research.guitar_fx_au_grid3 "$experiment" "$prior" "$stage"
done
```

The expanded configuration artifact is separately opt-in at
`$experiment/au-grid/selected-model.json`. On 288 fresh AU clips (36 new
configurations and held-out players), delay MAE improves 85.0 to 52.4 ms,
feedback MAE 0.071 to 0.065, mix 0.096 to 0.071, and nominal amp gain fraction
0.168 to 0.148. Modulation rate is still a weak target. A held-out physical
Marshall gain sweep shows improved within-phrase relative gain ordering,
not improved absolute dial recovery. For this independent probe:

```sh
uv run --locked python -m research.guitar_fx_real_data "$experiment/marshall" --marshall
uv run --locked python -m research.guitar_fx_real_evaluate "$experiment/au-grid" "$prior" \
  "$experiment/marshall/manifest.json" marshall
```

A final, separately tuned stereo/cepstral rate head adds interchannel phase
and time-varying comb-filter evidence. On a second fresh Cory Wong setting
holdout (80 active-rate labels), its MAE improves 0.779 to 0.723 Hz; within
0.5 Hz coverage declines 43.8% to 36.3%. Repeated assessments of earlier
AU and EGFxSet examples improve MAE, but IDMT rate estimates regress.
This remains an optional candidate, not a universally reliable rate measurement.

```sh
uv run --locked python -m research.guitar_fx_mod_rate3 "$experiment" "$prior"
uv run --locked python -m research.guitar_fx_mod_rate3 "$experiment" "$prior" --test
uv run --locked python -m guitar_fx /path/to/guitar.flac \
  --model "$experiment/mod-rate/selected-model.json"
```

For existing nonstandard dataset locations, pass `--egfx-manifest PATH` and
`--idmt-manifest PATH` to the rate test command.

See the external experiment's `REPORT.md` for numeric tolerances, coverage,
paired per-item evidence and limits. The original v1/v2 artifacts still run.


### Real-recording family adaptation (opt-in)

Round 4 learns drive, modulation, delay and reverb presence and active
subtype from real monophonic recordings in addition to the original
synthetic, AU and actual separated training data. A learned note-like
audio gate abstains on other passages and returns the earlier v3
hypotheses. The scalar heads are unchanged, but a changed active-family
hypothesis can affect whether the CLI reports that family's scalar.
This is not a complete multi-effect classifier for a live mix.

The physical-instrument folds are distinct: the mixed artifact learns
IDMT Schecter and EGFxSet Stratocaster notes and is tested on IDMT
Chester notes. The cross-hardware artifact never learns from EGFxSet
and is tested on new EGFxSet notes. Bass instruments and the original
controlled tuning player guide selection. IDMT does not provide
performer identities, and EGFxSet uses one physical guitar; we cannot
claim player-disjoint performance or split EGFxSet by pickup as if
pickups were independent instruments.

**Correction (2026-12-04; [#51](../docs/accuracy-claims-corrections.md#pr-51)).**
The re-audit verified disjoint audio identities, not performers or unseen settings:
five IDMT settings recur across train/tune and 45 EGFxSet string/fret positions recur across
test cohorts on different pickups. The headline scores were not rerun.

The local experiment contains frozen source data manifests, official
archive CRC receipts and audio/model hashes. Reuse the original
round-3 data and rate-model artifact, including its fresh AU setting
receipts. In a fresh experiment directory, make the already obtained
second IDMT inner archive available at
`$experiment/data/idmt2/Gitarre monophon2.zip` and the measured cabinet
and room IRs at `$experiment/data/ir/` as described in the round-4
report. The bass stage uses the already downloaded outer archive
prefix. Keep dataset audio, model artifacts and experiment results local
and outside Git; see publisher licenses in the report.

```sh
prior=/Volumes/external/music/experiments/accuracy-20261203/guitar-fx-3
experiment=/path/to/new/experiment
for stage in freeze idmt-first idmt-second bass egfx; do
  uv run --locked python -m research.guitar_fx_real_round4_data "$experiment" "$prior" "$stage"
done
uv run --locked python -m research.guitar_fx_round4 "$experiment" "$prior" prepare
uv run --locked python -m research.guitar_fx_round4 "$experiment" "$prior" fit
uv run --locked python -m research.guitar_fx_round4 "$experiment" "$prior" test
```

The first selected artifacts improved real family agreement, but a
few controlled false routes reduced joint delay tolerance. The
conservative confirmation repeats the same training/tuning protocol
with the largest predeclared gate margin (0.1) and new real dry-note
keys. Use another fresh directory with the same cabinet/room IRs and
second IDMT inner archive in its data folder:

```sh
confirm=/path/to/new/confirmation
uv run --locked python -m research.guitar_fx_real_round4_data "$confirm" "$prior" freeze \
  --exclude-split "$experiment/split.json"
for stage in idmt-first idmt-second bass egfx; do
  uv run --locked python -m research.guitar_fx_real_round4_data "$confirm" "$prior" "$stage"
done
uv run --locked python -m research.guitar_fx_round4 "$confirm" "$prior" prepare
uv run --locked python -m research.guitar_fx_round4 "$confirm" "$prior" fit --minimum-margin 0.1
uv run --locked python -m research.guitar_fx_round4 "$confirm" "$prior" test --fresh-au
```

The conservative mixed candidate improves exact four-family agreement
on 960 new held-out IDMT Chester notes from 25.3% to 69.2% (+43.9
percentage points; paired dry-note cluster 95% interval +40.6 to
+47.0 pp). All 1,304 controlled predictions, including the original
AU/separated sets and the separate rate-setting grid, remain equal
to v3. The separately fitted cross-hardware artifact improves fresh
EGFxSet notes from 9.2% to 26.2% (paired interval +11.3 to +23.1 pp);
all measured controlled scalar and exact-family metrics remain equal,
with one improved separated reverb decision. Hardware-note accuracy
is still weak. Use the conservative mixed candidate for audition;
neither candidate changes the default signal rules, stem audio, or
any device. Pass the local artifact explicitly:

```sh
experiment=/Volumes/external/music/experiments/accuracy-20261203/guitar-fx-4
uv run --locked python -m guitar_fx /path/to/guitar.wav \
  --model "$experiment/conservative/mixed/selected-model.json"
```

The output includes
a routing score and active-routing indicator under `measurements`.
The external report specifies the exact family accuracy, paired
dry-note cluster confidence intervals, controlled non-regression
checks and unresolved real-hardware limitations.

## Guitar tone inverse matching (opt-in)

Unlike the effect classifier, `guitar_tone_match` renders candidate amp, cab/mic, drive,
compression and post-FX settings against an actual reference stem. It uses macOS,
the installed Archetype Nolly X Audio Unit, Pedalboard, and the existing Tone runtime.
It never invokes Cortex Control, MIDI, or a preset save. For a useful comparison,
record your own clean DI of the same part, with no effects. Select a short window
with representative playing and note decays.

```sh
experiment=/Volumes/external/music/experiments/accuracy-20261203
uv run --locked --offline python -m guitar_tone_match /path/to/guitar.flac \
  /Volumes/external/music/outputs/my-new-tone-match \
  --model "$experiment/guitar-fx/round2/models/selected-model.json" \
  --start 30 --duration 4 --di /path/to/played-dry.wav --di-start 0
```

Without a matching own DI, prepare a manifest of dry guitar recordings whose
performances do not overlap the reference. Each row has a path (absolute or
relative to the manifest), and an optional id. The CLI chooses a coarse
spectral-range/articulation match starting at one second. Similarity cannot
identify whether a processed reference came from the same performance.
Do not offer the reference's original dry recording as a candidate.

For example, when the reference is known to be from held-out GuitarSet players
04/05, use only the earlier training players as a probe library. Do not use
the full dataset manifest. Choose a new manifest path:

```sh
library=/path/to/new/disjoint-di-library.json
uv run --locked --offline python -c \
  'import json, sys; print(json.dumps([r for r in json.load(open(sys.argv[1])) if r["split"] == "train"]))' \
  "$experiment/guitar-fx/data/guitarset/manifest.json" > "$library"

uv run --locked --offline python -m guitar_tone_match /path/to/guitar.flac \
  /Volumes/external/music/outputs/my-new-library-match \
  --model "$experiment/guitar-fx/round2/models/selected-model.json" \
  --probe-library "$library"
```

For a known original DI, pass its `--reference-di-id ID` (requires IDs on every
library row), its `--reference-di-sha256 SHA256`, or both; candidates matching
either are excluded before ranking. A known original DI hash also prevents
using that file as an explicit `--di`. Identical reference file hashes are
always excluded. Unknown provenance, transformed copies with an unknown
original hash, and aliases with different IDs cannot be reliably detected.
The output labels library selection as `library_di` and records
`probe_independence: unverified` even when known original IDs/hashes are excluded.

The `GUITAR_TONE_DI_LIBRARY` environment variable can supply the manifest.
Use a fresh output directory. The default input convention is RMS 0.12 with a peak
guard; `--preserve-di-level` uses the recorded level of a calibrated own DI instead.
Neither convention identifies the original guitar or its input gain. Mono references
are compared to folded mono outputs; no stereo effect is inferred from missing stereo.
The reference and own DI are truncated to the same available duration before
estimation and rendering (minimum one second); library probes must cover the
actual reference window. The receipt distinguishes requested_duration_s,
actual duration_s and model_window_matches. Use the frozen version-2 model and
four-second window for the measured comparison. Without `--model`, the rules
provide the initial candidate. A shortened window or custom budget is outside
the frozen benchmark.

The output directory contains:

- `match.json`: initial v2 estimates, optimized and quantized AU settings,
  current installed AU binary hash, full readback, exact candidate trace, and
  QC listening candidates.
- `reference.wav`: level-matched original excerpt (different performance if an
  alternate DI was used).
- `initial.wav`, `matched.wav`, and `default.wav`: A/B renders of the same probe DI,
  using the initial projection, best rendered candidate, and fresh AU default.

The loss compares multi-resolution spectral envelopes, level-conditioned spectral
contrast and harmonic/noise proxies, dynamic distributions, modulation power,
echo recurrence and natural decay. It does not compare waveforms or assume identical
notes/phase. Only the active amp-matched cabinet and audible mic controls are
searched: the AU's independent unlinked cab selector and link-on mic edits were
acoustically inert in the host probe despite readback. Nolly's four amp families,
their respective cabinet ordinal, three mic types, mic position/distance, bass/treble,
native compressor/OD/delay/reverb and Pedalboard chorus (after the AU) are supported.
Other effects, mids/presence/master, independent cabs, dual cabs and arbitrary routing
are not recovered; fixed AU controls are retained in the readback.

The `preferred_licensed_blocks` field uses the QC catalog's Nolly plugin-ported block
names and their required Archetype Nolly X license. The native stock block list is an
unranked approximate listening alternative, not a measured equivalence. Neither AU
dial parity nor QC acoustic parity is established by a shared block name.
No spreadsheet tone tags, unverified model ranking or hardware automation is used.

When verified QC reamp data are available, opt in with `--qc-lookup MANIFEST` and
`--qc-lookup-input INPUT_ID` (when more than one recorded DI is available).
The separately developed optional `quad_cortex.reamp_dataset` loader checks the
capture/input hashes and readback receipts. Only verified fresh rows can enter
the ranker; historical scenes are test-only. The lookup ranks exact measured settings
from the selected fixed DI and writes `qc-lookup-best.wav`; it cannot synthesize
unrecorded stock amp/knob responses or the user's DI. A manual `{"schema": 1,
"captures": [...]}` manifest can instead provide `device`, `settings`, `path`,
`start_s`, and `duration_s` per row. With `--qc-lookup-input INPUT_ID`,
only rows whose `di` field equals that ID are ranked; an absent match is an error.
Such rows are reported as user-supplied, readback-provenance-unverified audio
rather than verified QC captures.

Reproduce the different-DI benchmark using new external output:

```sh
prior=/Volumes/external/music/experiments/accuracy-20261203/guitar-fx
techs=/Volumes/external/music/experiments/accuracy-20261203/tab-strings/independent/manifest.json
work=/path/to/new/experiment
mkdir -p "$work"
uv run --locked --offline python -m research.guitar_tone_evaluate "$work" freeze \
  --prior "$prior" --techs "$techs"
uv run --locked --offline python -m research.guitar_tone_evaluate "$work" tune \
  --model "$prior/round2/models/selected-model.json"
uv run --locked --offline python -m research.guitar_tone_evaluate "$work" summarize-tune
uv run --locked --offline python -m research.guitar_tone_evaluate "$work" test \
  --model "$prior/round2/models/selected-model.json"
uv run --locked --offline python -m research.guitar_tone_evaluate "$work" summarize-test
uv run --locked --offline python -m research.guitar_tone_metrics "$work" test
```

The tuning and held-out splits are disjoint by source/probe player and piece.
Reused separated windows are actual prior Slakh mixtures and BS Roformer guitar
estimates, not additive-noise mocks. The original DI and known settings create
the reference and same-probe oracle only; the search never receives them.
The tuning-selected 36-render balanced objective reduced clean-reference
profile distance from 0.2896 to 0.1832 on all 18 different-DI heldout clips
(paired gain 0.1064, 95% piece-bootstrap interval 0.0578–0.1915), with all 18
improving. On six actual separated references it reduced clean distance from
0.2338 to 0.1636 (gain interval 0.0471–0.0835). Independent log-mel distance
improved from 5.832 to 3.181 dB overall and 4.643 to 2.964 dB after separation.
Exact nominal amp family improved from 27.8% to 50.0%, while mic identity,
EQ and compression can worsen. Scores are acoustic proxies, not human
listening results; equivalent audible tones need not recover unique physical
settings. A separate 12-scene real Quad Cortex Out 3 capture test on alternate
Miyavi Telecaster pickup takes reduced normalized-input profile distance from
0.3942 to 0.3098 (paired slot gain interval 0.0513–0.1209) and independent log-mel
distance from 8.048 to 5.948 dB. Preserving the recorded DI input level on
the same 12 scenes reduced profile distance from 0.4033 to 0.3095 and log-mel
distance from 7.154 to 5.363 dB under the unchanged search configuration.
All 12 profile distances improved in both modes. Original switches and stock
amp/cab identities are not uniquely recovered; normalized stock amp name
matches remain 2/12 and recorded-level matches are 1/12. No new hardware
capture or PCOM-equivalence proof exists. See the external `guitar-tone-match/REPORT.md`
for frozen results, scope, paired raw-dial errors, variation floors and both
real-QC input-level conventions.

## Multi-family guitar tone matching (experimental, opt-in)

The separate `guitar_tone_match2` command extends the Nolly-only matcher with Cory Wong X
and Tim Henson X amp families, measured independent cabinet/mic impulse responses,
Nolly Original graphic EQ and a bounded sensitivity search. Existing
`guitar_tone_match` behavior is unchanged; no existing pipeline calls v2 automatically.
The frozen tuning selection is strong ridge (16), three starts, and a maximum 200 A+B
renders. This is the default of the new opt-in command only. On 18 held-out different-DI
H1 excerpts reused from the first matcher, profile distance improves from .1832 to .1282
(paired 95% piece-bootstrap gain interval .0401–.0691); secondary log-mel improves from
3.181 to 2.488 dB. On the 14 clean H2 extended-family/independent-cab truths it improves
from .2439 to .1945 and 4.372 to 3.423 dB. On 12 real QC captures in both input conventions,
profile distance improves from .3098 to .2338 (normalized DI) and .3095 to .2364 (preserved DI);
both paired slot intervals are positive. Exact H1 amp identity falls from 50% to 27.8%,
and H2 cabinet/mic identity gates fail. This supports a better audition candidate,
not better unique dial or mic recovery. See the frozen external experiment report.

**Correction (2026-12-04; [#68](../docs/accuracy-claims-corrections.md#pr-68)).**
The completed tone audit found that the original PR mislabeled the 14 clean H2 renders
(.2439 to .1945) as separated. On the six actual separated H1 references, clean-target
profile distance improves from .1636 to .1341 (lower is better; five of six improve).
The secondary log-mel metric was withheld from candidate ranking and selection but
overlaps the spectral objective. H1 same-probe truth-render distance worsens from
.1969 to .2134; the QC 24 rows are two input-level treatments of the same 12 captures.
These distances are feature-matching measurements, not independent listening or
hardware-chain comparisons.

Use the installed macOS Audio Units and the locked Tone runtime. Build the IR asset
once to a new external path, never into Git. The command measures each named cabinet
and distinct raw mic state on the selected position/distance grid, checks its two-amplitude
linearity, and
saves current AU binary hashes and the measured EQ model. A loader rejects incompatible
AU binaries or missing linearity/raw microphone evidence. Nolly exposes duplicate display
labels for acoustically distinct raw mic states; the asset and matched receipt keep those
raw identities separate, not as verified QC controls. The default refined 11×7 grid
(10 position steps and 6 distance steps) is based on a sampled
Nolly cabinet measurement, not a hardware-equivalent mic model.

```sh
experiment=/Volumes/external/music/experiments/accuracy-20261203
work="$experiment/guitar-tone-match-2"
uv run --locked --offline python -m guitar_tone_rigs build-cabs "$work/cabs-new.npz" \
  --position-steps 10 --distance-steps 6 --workers 4
uv run --locked --offline python -m guitar_tone_match2 /path/to/guitar.flac \
  "$work/new-audition" --di /path/to/dry.wav --cab-irs "$work/cabs-new.npz" \
  --model "$experiment/guitar-fx/round2/models/selected-model.json" \
  --qc-sheet "$experiment/qc-device-sheet" --duration 4 --ridge strong --starts 3 --budget 200
```

Use a distinct dry performance for the probe, preferably the same part played again.
Like v1, the CLI supports `--probe-library`, known-original exclusion by
`--reference-di-id` / `--reference-di-sha256`, common-window truncation, and
`--preserve-di-level` for a calibrated own DI. Distinct file hashes cannot prove
unknown performance provenance. The report contains the exact input paths/hashes,
input-level convention, matched settings, AU readbacks, per-dial sensitivities,
model-versus-real-EQ reload loss, and measured asset hash. The output WAVs are the
reference, v1 estimate, fresh Nolly default, and the actual final v2 audition.
All renders stay local. The EQ model guides search; the final audio uses actual AU EQ
where active and the measured cabinet IR.

With `--qc-sheet`, both CSV files and every possible emitted name are validated before search
or output creation. Duplicated block names are disambiguated by plugin. The receipt uses
the validated catalog snapshot, and `match.json` is written before the audition WAV files.
Cabinet ordinal mapping, exact knob parity and hardware acoustic equivalence remain
unverified. Do not infer the original pickup or exact rig from a level-invariant match.

**Correction (2026-12-04; [#68](../docs/accuracy-claims-corrections.md#pr-68)).**
At audited revision `009d491`, late QC validation could leave four WAVs without `match.json`;
the old 5/3 position/distance default failed the sampled 1 dB check (1.35 dB). The current
preflight and receipt order above replace that behavior. The CLI now defaults to 10/6 steps,
rejects nonpositive grid steps, and reports invalid runtime inputs with a nonzero exit.
The completed tone re-audit reproduced the profile headline and corrected the cohort label
above; neither audit establishes listening or hardware parity.

The reusable evaluation is `research.guitar_tone2_evaluate`. The frozen measured asset
is `cabs-refined-3.npz` in the external `guitar-tone-match-2` experiment directory. Its
frozen split, selection, paired results and report live there too. It uses separate tuning and held-out commands; selection requires
all tuning rows, and held-out rendering requires the frozen selection. Run the Tone
verification commands below and compare the saved WAVs on a representative different-DI
phrase before using the new candidate for rehearsal.

## Verify

The complete suite requires the locked optional measurement group (SciPy). Use a separate
`UV_PROJECT_ENVIRONMENT` if preserving an existing installed environment.

```sh
uv run --locked --offline ruff check .
uv run --locked --offline mypy --explicit-package-bases .
uv run --locked --offline --group measurements python -m unittest discover -v
```

The full suite includes MiniFreak integration checks that require the installed Arturia factory
library and MiniFreak V. The Mantra and Neural DSP tests verify synthetic preset bytes without
running an Audio Unit. Quad Cortex tests build the native helpers and run offline argument
validation; they never access the app or send MIDI. See
[MiniFreak validation history](documentation/validation.md) for prior checks and the [library regeneration commands](usage.md#regenerate-the-local-library).
