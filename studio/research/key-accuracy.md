# Key accuracy benchmark (2026-12-03)

Evaluate the existing Studio note-duration key candidate and a tempo-independent spectral key
estimator. The reference version is Music Lab master `cb6621bcf138e86690e272b4359ef0bef9448365`.
All evaluation media, split manifests, training receipts, outputs and logs stay outside Git.
The product includes only the frozen 98 scalar coefficients, not an audio dataset or checkpoint.

## Data

- GTZAN: genre recordings; original Kraft and Lerch (2013) key labels
  ([annotation repository](https://github.com/audiocontentanalysis/dataset-gtzan-key),
  commit prefix `c6dc7fe`). Exclude -1 (unknown or modulating). Use the fault-filtered
  train/validation/test list distributed by [GTZAN-Bind](https://github.com/seungheondoh/gtzan-bind)
  at `ba33dc7`, from the [dnn-mgr GTZAN lists](https://github.com/coreyker/dnn-mgr/tree/master/gtzan).
  Audio mirror: [m-a-p/GTZAN](https://huggingface.co/datasets/m-a-p/GTZAN/tree/3b38eca127a9d82ab91ea1b5740add78f4cd9305)
  Kaggle archive (SHA-256 `01eb047f4d8bc85d8ab7b655ec99a741836fd8c57f527840366dc2ca0c1f7f6f`).
- GuitarSet v1.1.0: [doi:10.5281/zenodo.3371780](https://zenodo.org/records/3371780),
  mono microphone recordings and the JAMS key_mode label (lead-sheet key). Train players 00–02;
  tune player 03; test players 04–05. The same progressions occur across players, so this split
  tests player transfer, not unseen harmonic repertoire. The
  [byte-identical mirror](https://huggingface.co/datasets/Emulated-Inc/guitar-tablature-transcription/tree/e1afc7b196ef9731b3dfca6a5af10377afc3f56d)
  was verified against the published MD5s: annotation `b39b78e63d3446f2e54ddb7a54df9b10`;
  audio `275966d6610ac34999b58426beb119c3`.
- GiantSteps+ EDM Key: [doi:10.5281/zenodo.4153506](https://zenodo.org/records/4153506),
  annotations.zip MD5 `603183d92916313c97dae51edac7655f`. The original author
  [GiantSteps key dataset](https://github.com/GiantSteps/giantsteps-key-dataset), commit
  `6bcd492`, publishes the audio MD5s. `key_datasets` selects 100 single unambiguous
  major/minor tracks of confidence >=1, sorted by SHA-256 of ID, and all four multi-region
  tracks with valid second boundaries and interpretable major/minor labels. Every preview
  comes from the immutable m-a-p/GS mirror and must match the original MD5.
  This entire domain is test-only, not used for fitting or selection.

## Prepare

From the Studio checkout, use Python 3.12 and an external SSD directory. Do not sync the
installed model or production environments. The experiment used the dependency receipt
`key-only/requirements.txt` in the external directory; at minimum install numpy, scipy,
soundfile, mir_eval, onnxruntime, pretty-midi, imageio-ffmpeg and pytest. The stem experiment
additionally uses demucs and torch, with the existing local checkpoint. Ensure ffmpeg is on PATH.

```sh
export E=/Volumes/external/music/experiments/accuracy-20261203/tempo-key
export MCOPY_ASSETS_ROOT="$HOME/Projects/music/music-lab/studio"
export UV_CACHE_DIR="$E/cache/uv" PYTHONPYCACHEPREFIX="$E/cache/key-pycache"
mkdir -p "$E/datasets" "$E/cache"
uv venv --python 3.12 "$E/venv"
uv pip install --python "$E/venv/bin/python" -r "$E/key-only/requirements.txt"
```

Download the GTZAN archive from the audio mirror listed above, extract
`Data/genres_original/` to `$E/datasets/gtzan/`. Extract the key-label repository tarball
and fault-filtered-list repository tarball into `$E/datasets/`, retaining their archive
root directory names. Extract GuitarSet annotation.zip to `$E/datasets/guitarset/annotation/`
and audio_mono-mic.zip to `$E/datasets/guitarset/audio/`. Extract GiantSteps+ annotations.zip
(`new_annotations/`) and the original GiantSteps repository's md5/ subtree, retaining its
archive root, into `$E/datasets/giantsteps/`. With the public preview network available, run:

```sh
cd studio
"$E/venv/bin/python" -m research.key_datasets "$E/datasets/giantsteps"
```

The full command, URL and hash receipts and all per-file sha256 values are kept with the
external REPORT.md. Audio is not distributed in this repository.

## Reproduce

The baseline uses the current `_grid`, `source_timeline`, `GridTranscriber`, and
`features._key` path, without changing tempo or separation. For the solo guitar recordings,
the baseline uses the real supplied-guitar Basic Pitch route and the installed
nmp.onnx checkpoint. For GTZAN and EDM the baseline uses the actual mix-only DSP path.
The candidate uses the same decoded 22.05 kHz audio, narrow spectral peaks with estimated
global tuning, low-register chroma, and weighted major/minor triad votes.

```sh
"$E/venv/bin/python" -m research.key_accuracy "$E" train
"$E/venv/bin/python" -m research.key_accuracy "$E" tune
"$E/venv/bin/python" -m research.key_accuracy "$E" select
"$E/venv/bin/python" -m research.key_accuracy "$E" test
"$E/venv/bin/python" -m research.key_accuracy "$E" score
```

The train/tune/test extraction steps can be sharded using `--shards N --shard I` for I in
0..N-1. Selection checks completeness of training and tuning splits and writes
`key-only/locked.json`. The test stage refuses to start without it. Do not regenerate
selection after scoring the test split. Use a new experiment directory for a new trial.

The model selection compares five key profiles, bass and chord-root votes, note evidence,
12-second local aggregation, and a mode-specific transposition-equivariant conditional
logistic ranker (L2 penalties 0.001, 0.01 and 0.1). Select the winner by equal-weighted
mean of validation GTZAN and GuitarSet mir_eval key weighted scores. Keep the best
configuration in each method family frozen too. Track-level metrics use mir_eval 0.8.2
with its default ascending-fifth tolerance: exact 1, fifth 0.5, relative 0.3, parallel
0.2, other or unclassified 0. No estimate is excluded from the denominator.

The supplemental experiments use the already frozen main model:

```sh
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTORCH_ENABLE_MPS_FALLBACK=1
"$E/venv/bin/python" -m research.key_stem_accuracy "$E" tune \
  --models "$MCOPY_ASSETS_ROOT/models/torch/hub/checkpoints" --device mps
"$E/venv/bin/python" -m research.key_stem_accuracy "$E" test \
  --models "$MCOPY_ASSETS_ROOT/models/torch/hub/checkpoints" --device mps
"$E/venv/bin/python" -m research.key_region_accuracy "$E" tune
"$E/venv/bin/python" -m research.key_region_accuracy "$E" test
"$E/venv/bin/python" -m research.song_key_evidence \
  "$E/key-only/song-manifest.json" "$E/key-only/locked.json" "$E/key-only/songs"
```

Only the locally installed four-stem Demucs checkpoint is loaded for the stem experiment;
no new separation is required for the product key estimator. The experiment scores
mix, non-drum sum, accompaniment and a separate bass chroma variant on the same excerpts.
Regional evaluation measures time-weighted key score, exact match, and coverage for
existing Studio bar sections; the test modulation annotations are never used as input
boundaries for prediction. The song manifest names the source file and the hash in
the song note, and separately lists any existing stems. The song analysis is not training
or independent human ground truth.

## Results and checks

The external `REPORT.md`, `key-only/tuning.json`, `key-only/locked.json`,
`key-only/test-summary.json`, and `key-only/test-predictions.json` contain the actual results,
per-item estimates and the frozen weights. Each extracted row records the original audio SHA-256
and spectral evidence. Keep the results external and review model key hypotheses by ear.

From Studio, run `make check` and the supplemental metric tests with the experiment Python:

```sh
"$E/venv/bin/python" -m pytest -q tests/test_key_estimation.py tests/test_key_accuracy_metrics.py
```

## Product key candidate

The default global key estimate uses the selected mode-specific ranker in
`acoustic/key_model.py` and `acoustic/key_estimation.py`. Both
`AudioAnalyzer.analyze` and the aligned-bundle `arrangement_source.build_source`
publish the same key candidate from the prepared mix audio. No additional runtime,
model download, separation, tempo inference, or audio writes are needed for the key
estimate. Silence, unpitched audio, and insufficient tonal evidence remain unclassified.
The output is still a candidate, not a verified key. The existing chord and local
key-region logic is preserved; the regional experiment did not establish a robust
default replacement.


### Review corrections

The shipped global estimator additionally requires at least three distinct pitch classes
with at least 0.30 seconds (or 1.5% of the audio duration, whichever is greater)
of accumulated stable, narrow spectral peak support each.
A peak must have at least 0.5% of sub-5 kHz signal power in three adjacent FFT bins and
at least 60% of its 13-bin neighborhood power; support must persist for three
consecutive analysis frames. This excludes the concentrated but sweeping peaks in
drum transients without allowing sparse artifacts to accumulate into a key over a long
percussion recording. The frozen ranker's features and weights have not changed.

Keep the original selection/score receipts historical. To measure the shipped guard
directly from all held-out raw audio while verifying previously recorded hashes:

```sh
"$E/venv/bin/python" -m research.key_accuracy "$E" score-product
```

This writes separate `key-only/product-guard-summary.json` and
`key-only/product-guard-predictions.json` receipts. The regional benchmark explicitly
recomputes the old note-duration global fallback for sources without local regions,
rather than reading the current analyzer's global field. To reproduce the historical
regional comparison, run with a new output root linked to the same datasets and copied
frozen key and regional locks; do not reuse stale regional result rows.

**Correction (2026-12-04; [#39](../../docs/accuracy-claims-corrections.md#pr-39)).** All 30
GuitarSet test compositions occur in training. The three-corpus weighted macro 71.18% includes 77.0%
GuitarSet; the other two yield 68.26%. GTZAN has six within-test duplicates and GiantSteps+ is EDM
only.
