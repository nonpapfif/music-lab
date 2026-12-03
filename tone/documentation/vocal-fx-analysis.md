# Vocal FX calibration and evaluation

The analyzer is an offline, on-demand starting-point estimator for Mantra, not evidence of
original studio plug-ins. It requires Python 3.12, NumPy and FFmpeg for inference. Controlled
training uses human singing recordings and manually specified effect chains; the source is
never an input to the blind estimator. The plugin version for this experiment is Mantra 1.2.1.

## Dataset and fixed split

- VocalSet 1.2, Wilkins, Seetharaman, Wahl and Pardo (2018), [record and CC BY 4.0
  license](https://zenodo.org/records/1442513). Use the unmodified long-straight A vowel
  recordings from the [VocalSet voicebank mirror at the pinned
  revision](https://github.com/mblackman/vocalset-vowel-voicebanks/tree/c48ab544e94e9788fec11be52b365026bb4a017c/source/vocalset).
  Singers f1–f6 and m1–m6 are tuning, f7–f8 and m7–m8 test. The split is by singer.
- vocadito, Bittner et al. (2021), [dataset and CC BY 4.0
  license](https://zenodo.org/records/5578807). Tracks 1, 2, 10, 13, 35 and 37 from six distinct
  singers serve as an additional phrase-domain transfer set; tracks 2 and 10 also use Mantra.
  These device recordings are isolated singing, not guaranteed anechoic or close-mic.
  Labels describe added processing. They never enter calibration.
- The optional contamination test uses Slakh2100 virtual-instrument music as accompaniment
  at equal excerpt RMS with a single shared anti-clipping gain. Use excerpts from the
  [Slakh dataset](https://www.slakh.com/) and record their exact source and hashes.

The renderer normalizes the input peak, trims very low-level leading/trailing samples,
limits the singing segment to ten seconds, fades the final ten milliseconds, and adds silence.
An independently generated noise burst precedes the singing by over four seconds to measure
the impulse response; the analyzer receives only the subsequent singing and tail, not the
calibration burst. The AU host must report the requested parameters back. Each isolated effect
has two independently randomized settings per VocalSet singer/engine, plus a dry render and
three stacked chains. Pedalboard lacks a pitch-correction processor; Tune labels come from AU
renders only. Pedalboard chorus, EQ, delay, pitch shift, reverb, saturation and compression
have their own native controls; equivalent normalized labels are approximate across engines.

## Reproduce on macOS

Use an external output directory, Python environment and package cache. Work in the Tone
checkout, not the main checkout's live environments. Save source files under `$E/vocalset`;
download `f{1..8}_long_straight_a.wav` and `m{1..8}_long_straight_a.wav` from the pinned mirror
above, and unpack the vocadito zip (MD5 `dea40fd18f14d899643c4ba221b33a46`) under
`$E/vocadito`. Keep the dataset license files. The experiment has a receipt with SHA-256
values for each input, AU binary, host source/binary, and model checkpoint.

```sh
E=/Volumes/external/music/experiments/accuracy-20261203/vocal-fx
export UV_CACHE_DIR="$E/cache"
uv venv --python 3.12 "$E/venv"
uv pip install --python "$E/venv/bin/python" numpy scipy==1.18.1 pedalboard==0.9.22 scikit-learn
swiftc -O -suppress-warnings scripts/render_fx.swift -o "$E/host"
P="$E/venv/bin/python"
for engine in au pb; do
  "$P" -m research.render_vocal_fx "$E" --engine "$engine" --split tune --workers 2
  "$P" -m research.render_vocal_fx "$E" --engine "$engine" --split test --workers 2
  "$P" -m research.render_vocal_fx "$E" --engine "$engine" --split phrases --repeat 1 --workers 2
done
"$P" -m research.evaluate_vocal_fx "$E" extract --split tune --workers 3
"$P" -m research.evaluate_vocal_fx "$E" extract --split tune --active --workers 3
"$P" -m research.evaluate_vocal_fx "$E" calibrate
for split in test phrases; do
  "$P" -m research.evaluate_vocal_fx "$E" extract --split "$split" --workers 3
  "$P" -m research.evaluate_vocal_fx "$E" score --split "$split"
  "$P" -m research.evaluate_vocal_fx "$E" extract --split "$split" --active --workers 3
  "$P" -m research.evaluate_vocal_fx "$E" score --split "$split" --active
done
"$P" -m research.vocal_pitch_ground_truth "$E"
```

Use fresh render directories for a new run. Feature caches and the generated JSON calibration
remain external. Calibration uses four singer-group folds, comparing raw measurements,
robust-scaled nearest neighbours, extra-trees, median tuning priors and echo-peak fusion.
The tuning set includes 504 full renders and 300 fixed cropped views from the same singers
without the appended tail (first variant per effect and all stacked chains). Both views remain
in the same singer fold. This guards against learning a guaranteed silence as a shortcut.
Only tuning data are used to select thresholds and parameter methods. The frozen external
`calibration.json` contains plain JSON decision trees, the exact feature schema and decisions,
not executable serialized Python objects. The held-out scorer rejects tuning singer IDs.
`*-per-item.csv` contains every labelled metric. `*-summary.json` records MAE and spread for
continuous parameters, F1/accuracy and confusion counts for presence and discrete flags.
Each numerical parameter is scored on clips carrying that label regardless of the presence
decision; examine effect misses separately. Harmony intervals are in signed semitones for
chromatic labels and signed scale steps in scale mode. Conditional interval errors are reported
separately by unit when the predicted mode matches; the joint exact-mode-and-interval score
counts wrong mode as a miss. No BPM is inferred from isolated singing.

The independent human F0 annotation test uses 64 ms frames, 20 ms hop, frame-center time,
nearest annotation timestamp and a 50-cent pitch tolerance. It records raw pitch and chroma
accuracy, voicing recall and false alarms. It does not score notes, onsets or offsets.

## Measure separation impact

The separation experiment preselects dry, the first setting of each effect and all stacked
chains from the held-out VocalSet f7 Pedalboard and f8 Mantra tracks. Each batch records
sample offsets, gains and accompaniment identity. Run the normal local default with the
installed MSST environment, then cut its wet vocal stem back into the original test clips.

```sh
export MCOPY_ASSETS_ROOT="$HOME/Music/music-lab/studio"
"$P" -m research.separate_vocal_fx "$E" "$E/separation-pb-f7" prepare \
  --engine pb --source "$E/renders/pb/f7_long_straight_a" --accompaniment /path/to/music.wav
"$P" -m research.separate_vocal_fx "$E" "$E/separation-pb-f7" run \
  --studio "$(cd ../studio && pwd)" --interpreter "$MCOPY_ASSETS_ROOT/environments/msst/bin/python"
"$P" -m research.separate_vocal_fx "$E" "$E/separation-pb-f7" extract
```

Repeat for `separation-au-f8` with `--engine au` and `$E/renders/au/f8_long_straight_a`.
After both batches, run `research.evaluate_vocal_fx ... score --split test --paired` and
`... score --split test --separated`. Compare those identical excerpts; an all-test versus
small-separation-subset comparison would confound the result. Wet-reference SI-SDR is separate
from effect-parameter error. No separation defaults or original audio are modified.

When sharing the machine with other model workers, honor the supervisor's exclusive
separation reservation and lock before running the heavy separator.

## Blinded listening comparator

Only send explicitly authorized public test excerpts to an audio-capable listening model.
The 2026-12-03 experiment copied eight held-out Mantra renders to randomized names
`agy-sample/clip-A.wav` through `clip-H.wav`; `agy-sample-manifest.json` maps names to their
ground-truth JSON files and was not provided to the model. The prompt, usage receipt, stream
event log and stderr remain alongside the clips. The user authorized one agy call at a
time with the shared `agy.lock`; timeouts are not retried.

```sh
"$P" -m research.score_vocal_fx_listening "$E"
```

The scorer requires successful completion and exactly the eight intended `read_file` paths.
It rejects other tools and missing clip IDs. Scores compare the listening model, raw signal
baseline and frozen calibrated estimator on the identical sample. Unknown answers are counted
as abstentions, not correct answers. Numeric listening errors use only answered labelled targets.

## Verification

```sh
uv run --locked --offline ruff check .
uv run --locked --offline mypy --explicit-package-bases .
uv run --locked --offline python -m unittest tests.test_vocal_fx -v
```

Tests cover known synthetic delay, exponential decay, signed harmony, schema matching,
qualified fields, literal field compatibility, source preservation and real CLI output.
The experiment report and per-item metrics are external at
`/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/REPORT.md`. Results describe
controlled inputs only. Human listening, original studio processing and broad real-world
generalization must be assessed independently.
