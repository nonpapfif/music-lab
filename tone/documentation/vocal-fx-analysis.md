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
- Harmony refinement: vocadito tracks 4, 6, 7, 12, 24 and 33 are six other singers used
  for joint harmony calibration. They do not enter the main effect-presence model.
  The fresh VocalSet harmony challenge uses f9, m9, m10 and m11, never used for tuning
  or the earlier test. Each singer has six chromatic and four Major signed AU variants
  and six PB chromatic variants. AU tonic varies by recording.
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
"$P" -m research.harmony_challenge "$E/harmony-challenge" "$E" --split tune --workers 3
"$P" -m research.evaluate_vocal_fx "$E/harmony-challenge" extract --split tune --workers 3
"$P" -m research.evaluate_vocal_fx "$E" calibrate
for split in test phrases; do
  "$P" -m research.evaluate_vocal_fx "$E" extract --split "$split" --workers 3
  "$P" -m research.evaluate_vocal_fx "$E" score --split "$split"
  "$P" -m research.evaluate_vocal_fx "$E" extract --split "$split" --active --workers 3
  "$P" -m research.evaluate_vocal_fx "$E" score --split "$split" --active
done
"$P" -m research.vocal_pitch_ground_truth "$E"
# Download f9, m9, m10, m11 long_straight_a WAVs from the pinned mirror into
# "$E/harmony-challenge/new-singers" before this test-only step.
"$P" -m research.harmony_challenge "$E/harmony-challenge" "$E" --split test --workers 3
"$P" -m research.evaluate_vocal_fx "$E/harmony-challenge" extract --split test --workers 3
```

The review revision is stored in `vocal-fx/revision-2`. To reproduce the repair from
the original experiment rather than rerender every unchanged example, use
`research.repair_vocal_fx_eq ORIGINAL NEW`. It creates a new tree, links unchanged
audio and labels, rerenders the 52 affected AU examples, and rejects isolated shelf
probe responses more than 2 dB from the requested gain. The AU's EQ-band automation
flags labeled Active are bypass flags. Its high shelf must be 0 while other bands
are 1. The original schema-2 model and data receipts remain archived; use schema 3
with the corrected renderer, not obsolete original calibration JSON.

Use fresh render directories for a new run. Feature caches and the generated JSON calibration
remain external. Calibration uses four singer-group folds, comparing raw measurements,
robust-scaled nearest neighbours, extra-trees, median tuning priors and echo-peak fusion.
The tuning set includes 504 full renders and 300 fixed cropped views from the same singers
without the appended tail (first variant per effect and all stacked chains). Both views remain
in the same singer fold. This guards against learning a guaranteed silence as a shortcut.
The revised harmony model compares constant-semitone and moving Major-scale hypotheses
across the lead pitch classes and a phrase-level unknown tonic, folds octave aliases,
and fits a joint ten-class interval/mode classifier using the 72 original harmony views
plus 96 new phrase-tuning examples. Grouped tuning-only CV selects the direct, forest or
hybrid rule; decisions for mode, interval and direction derive from one joint class.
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
export MCOPY_ASSETS_ROOT="$HOME/Projects/music/music-lab/studio"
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

The fresh harmony separation challenge uses `prepare_labels` from
`research.separate_vocal_fx` for two batches: all ten AU variants of f9 plus all six PB
variants of m9, and all ten AU variants of m10 plus all six PB variants of m11. Use
the same labelled input rows and the saved Slakh accompaniment files, run and extract
with the corresponding challenge root, then compare the original schema-2 model
and current frozen estimator on identical inputs:

```sh
"$P" -m research.score_harmony_challenge ORIGINAL CORRECTED
```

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

**Correction (2026-12-04; [#43](../../docs/accuracy-claims-corrections.md#pr-43)).**
The original PR mixed two experiment editions. The revised run has effect macro-F1
0.236 to 0.685 on 168 renders from four sustained-vowel recordings, delay MAE
58.77 to 19.80 ms (32 positives), RT60 MAE 1.509 to 0.509 s (24 positives),
and separated macro-F1 0.221 to 0.462 (25 clips from two singers). The revised
listening-model versus analyzer comparison is 0.163 versus 0.385 on eight clips
(one exemplar changed; 55 of 72 model questions answered). An unanswered positive
counts as a miss. These are saved model answers, not human listening. The singer
split holds, but settings repeat across tune and test, including every harmony
challenge recipe. The harmony accuracy gain therefore measures new-voice transfer
at the tested settings.

## Verification

```sh
uv run --locked --offline ruff check .
uv run --locked --offline mypy --explicit-package-bases .
uv run --locked --offline python -m unittest tests.test_vocal_fx tests.test_mantra_au_contract -v
```

Tests cover known synthetic delay, exponential decay, signed harmony, schema matching,
qualified fields, literal field compatibility, source preservation and real CLI output.
Mantra AU integration tests exercise major/chromatic key and scale readback on legacy and
current stored layouts, the current-version template inventory, and actual broadband shelf
response at positive and negative gains. They use only offline AU instances and do not
modify installed presets or access audio devices.
The experiment report and per-item metrics are external at
`/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/REPORT.md`. Results describe
controlled inputs only. Human listening, original studio processing and broad real-world
generalization must be assessed independently.

## Second round

The second round uses only new vocadito singers for calibration and the new independent
challenge. The sources are the same public vocadito release listed above; no new download
or reserved evaluation data is used. Singer groups are checked against the metadata and
all twelve previously used vocadito track IDs. The fixed track IDs are:

| Split | Tracks |
| --- | --- |
| Tuning | 5, 11, 14, 18, 20, 22, 25, 27, 30 |
| Test | 15, 19, 21, 23, 26, 29, 32, 34 |

The real AU and Pedalboard include six signed shelf gains at 4420 Hz and four additional
shelf cases at 2500 and 6500 Hz, known effect-presence labels, four AU Tune attacks,
four signed Major and four Natural Minor AU harmonies, and signed chromatic harmonies.
There are also three variants each of delay, reverb, compression and chorus, a combined
EQ/compression/reverb chain, and an unprocessed control, per engine and singer.
All AU settings are checked against host readback, with independent probe validation
for the isolated shelf gains and additional cutoff frequencies. The existing PR 39 ranker
chooses the simulated major-scale tonic from the dry recording (relative major for a minor
candidate, C if the ranker abstains). The Natural Minor settings use the relative minor tonic.
These are controlled rendering settings, not annotated keys of the original songs.
Direct AU Key Root Note controls use C=0; serialized Mantra preset-key fields use A=0.
The corrected-key revision regenerates the affected diatonic renders and evaluates
separation with the original accompaniment offsets and a separate diatonic-only batch.

The long-term spectral ratio compares band power against a dry-voice prior fitted on
the tuning singers. Low and mid frequency band ratios predict the expected upper
dry spectrum. Residuals, spectral envelope statistics, and candidate evidence support
shelf estimates. Pitch correction is assessed using two low-band autocorrelation frame
lengths, fractional-semitone occupancy, and contiguous grid dwell. The degree histogram
matches observed signed intervals to candidate chromatic or scale-based intervals. Where
a tonic and Major/Natural Minor mode are known, use that scale. Unknown-key scoring
profiles candidate Major roots since the relative minor pitch sets are identical.
A mode classifier may switch the original third/fifth family between chromatic and
diatonic, with the original signed direction preserved.

The original schema-3 calibrated estimator remains the comparator and supplies all
unselected scores. New heads compete against it using three singer-disjoint tuning folds.
Numeric heads are selected only if mean absolute error improves by at least two percent
in tuning. Effect-presence heads need at least 1.5 percentage points of tuning F1
improvement. Candidate families include regularized linear heads, shallow forests, raw
ratio/grid evidence and fusion with the original estimates. The selected tuning-only schema-4 research artifact is plain JSON with the full base
model embedded. The product evaluator overlays only the Tune presence and attack heads,
with the original schema-3 thresholds and decisions for all other effects.

To reproduce in the Tone checkout, using the prior public-data and plugin runtime:

```sh
E=/Volumes/external/music/experiments/accuracy-20261203/vocal-fx-2
OLD=/Volumes/external/music/experiments/accuracy-20261203/vocal-fx
BASE="$OLD/revision-2/calibration.json"
P="$OLD/venv/bin/python"
BACKING=/Volumes/external/music/experiments/accuracy-20261203/separation-sdr/datasets/slakh-priority-excerpts
mkdir -p "$E"
for split in tune test; do
  "$P" -m research.vocal_fx_round2_data "$E" "$OLD" --split "$split"
  "$P" -m research.vocal_fx_round2_data "$E" "$OLD" --split "$split" --extra-only
  "$P" -m research.vocal_fx_round2_features "$E" "$BASE" --split "$split"
done
for phase in regular extra; do
  if [ "$phase" = extra ]; then
    "$P" -m research.vocal_fx_round2_features "$E" "$BASE" --split tune \
      --domain prepare --extra --backing "$BACKING/Track01960/mixture.wav"
    "$P" -m research.vocal_fx_round2_features "$E" "$BASE" --split test \
      --domain prepare --extra --backing "$BACKING/Track02003/mixture.wav"
  else
    "$P" -m research.vocal_fx_round2_features "$E" "$BASE" --split tune \
      --domain prepare --backing "$BACKING/Track01960/mixture.wav"
    "$P" -m research.vocal_fx_round2_features "$E" "$BASE" --split test \
      --domain prepare --backing "$BACKING/Track02003/mixture.wav"
  fi
done
```

The separation challenge uses the fixed first seven seconds of each selected render,
equal wet-vocal and accompaniment RMS, and one-second guards. Nine examples from each
singer include dry, two shelf gains and an alternate-cutoff shelf, two Tune attacks,
a chromatic harmony and both diatonic modes. Only run the registered
`guitar-bsroformer` separator with a granted shared queue/lock turn. No default
separation route is changed. For each prepared batch under `$E/separation/{tune,test}`,
use the established separator path:

```sh
export MCOPY_ASSETS_ROOT="$HOME/Projects/music/music-lab/studio"
"$P" -m research.separate_vocal_fx "$E" /path/to/batch run \
  --studio "$(cd ../studio && pwd)" \
  --interpreter "$MCOPY_ASSETS_ROOT/environments/msst/bin/python"
```

Once the batches have completed, extract paired clean and separated features and fit
the calibration. The fit reads only tuning rows, while the scorer verifies the freeze
hash and source/singer disjointness. The old PR 43 test sets are replayed only after
freezing.

```sh
for split in tune test; do
  "$P" -m research.vocal_fx_round2_features "$E" "$BASE" --split "$split" --domain separated
done
"$P" -m research.vocal_fx_round2_fit "$E" "$BASE" fit
"$P" -m research.vocal_fx_round2_fit "$E" "$E/calibration-v4.json" score
"$P" -m research.vocal_fx_round2_replay "$E" "$OLD" "$E/calibration-v4.json"
```

For an existing round-two experiment made before the AU root correction, preserve the
original audio, labels and scores. Regenerate only the 136 affected diatonic renders
and construct two corrected mixture batches containing 18 tuning and 16 test clips:

```sh
C="$E/corrected-keys"
"$P" -m research.repair_vocal_fx_round2_keys "$E" "$C" "$BASE"
```

Run the same registered separator with the shared queue/lock on each
`$C/separation/{tune,test}/corrected-diatonic` batch. The backing offsets and
seven-second windows are retained, with separate batch context. Extract the paired
and separated rows, then fit, score and replay at `$C` using the commands above.
Unaffected rows link to their original feature files. The corrected full calibration
is research-only. The shipped Tune candidate is exported from the independently
frozen original calibration whose 72 separated results supported Tune:

```sh
"$P" -m research.vocal_fx_round2_fit "$E" "$E/calibration-v4.json" export-tune
```

The separate clean-only ablation uses the same fit and score with `--clean-only`;
its expanded calibration is named `calibration-clean-only-guarded.json`. Its held-out
and legacy transfer results are recorded in the experiment's `REPORT-clean-only.md`.
Use the earlier schema-3 asset for its validated sustained-vowel domain. Per-example predictions, paired singer
bootstrap intervals, input/checkpoint receipts, and the frozen calibration are kept in
the external experiment directory. The product entry point accepts the separate `calibration-tune-separated-v4.json`
asset through the original `--calibration` option. It is derived byte-for-byte in
its Tune heads from the original frozen calibration; the full model is research-only. Supply `--key-mode minor` only
with a confirmed Natural Minor tonic. The estimator and JSON remain dry-reference-free
at inference, and presets still require audition on a real lead voice.

The shipped Tune head recovered 5 of 16 positives with 0 of 56 false positives
on the new separated holdouts. Transfer errors were singer-dependent: at 30-second
analysis duration, one of six earlier clean-phrase singers (vocadito_2) triggered
Tune on 10 of 24 untuned clips, and two of four earlier clean sustained-vowel singers
triggered Tune on untuned clips. The earlier vocadito_2 clips were not separated,
so their false-positive rate after separation remains unverified. Treat a positive
Tune result as a candidate to audition.

**Correction (2026-12-04; [#62](../../docs/accuracy-claims-corrections.md#pr-62)).** The 72 held-out
clips span eight singer-disjoint singers, 16 positives and 56 negatives. Recall is 5/16 (31%); zero
false positives applies only to this small test. Attack MAE and exact schema-3 parity were not
re-run here.
