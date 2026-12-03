# Synth tone evaluation

Run these on macOS from `tone/` with the regular Tone interpreter. Store every generated
audio and result file on the external experiment volume. Do not use a reserved holdout or
write to an existing source cache.

## Fresh render dataset

```sh
python -m research.synth_tone_eval /path/to/new/dataset
python -m research.synth_tone_eval /path/to/new/dataset --modulation
python -m research.synth_fresh_rank /path/to/new/dataset --split tune --stage clean
python -m research.synth_fresh_rank /path/to/new/dataset --split test --stage clean
```

The harness uses the installed default 48-candidate selector, the installed plugin, a fixed
three-gate MIDI performance, and a deterministic stratified split of source preset identities.
Each preset gets an unchanged candidate, an independent repeat, a random single edit, and a
random multiaxis edit. It records the installed plugin executable hash, source identities,
requested edits, actual normalized readback, and audio/preset hashes. It excludes external input,
silence and full scale. A failed edit has a receipt, not a fabricated successful take.
A different plugin identity requires a fresh dataset root. The optional modulation probes
add separately recorded LFO rate and fixed-matrix destination amount edits for bass, lead,
pad and strings when a free-running LFO is available. The fresh rank evaluator checks every
receipt and requires the dataset to be complete. For a separated subset, use its
`--stage prepare --mixture NEW_OUTPUT --accompaniment STEM_DIRECTORY` command to construct two
takes per represented label in one split. Run the same local Mega-53 synth separator into
`NEW_OUTPUT/separated`, then evaluate `--stage mix` or `--stage separated` with `--mixture NEW_OUTPUT`.
The selected score is fixed from the previous tuning mixture experiment; do not retune on
the fresh test queries.

## Replay verified song-matching cache renders

```sh
python -m research.synth_cache_eval CACHE NEW_OUTPUT --cases CASE_DIR ... \
  --tune-bed TUNE_ACCOMPANIMENT_STEMS --test-bed TEST_ACCOMPANIMENT_STEMS
python -m research.synth_rank_eval NEW_OUTPUT --split tune --stage clean
python -m research.synth_rank_eval NEW_OUTPUT --split tune --stage mix
python -m research.synth_rank_eval NEW_OUTPUT --split tune --stage separated
python -m research.synth_rank_eval NEW_OUTPUT --split test --stage separated
python -m research.synth_refinement_eval NEW_OUTPUT --split test --method shared --fine-baseline
python -m research.synth_song_candidates NEW_OUTPUT NEW_CANDIDATE_DIRECTORY --method shared
```

The cache format is the historical `minifreak-lab.match-render.v2` receipt. Each case must have
`phrase.mid` and `match/manifest.json`; cache WAV and preset state come from fresh-instance
renders. The split is fixed for the seven non-reserved 2026-11-23/25 song cases: Chamber of
Reflection and The Moment are tuning; Big Void and Wasurerarenaino intro are test. The split
separates source song phrases and edited source preset identities, not all factory distractors.
The accompaniment directories contain aligned instrumental/vocal FLAC stems from different
recordings. The mixture builder uses all unedited factory candidates plus two deterministically
selected edited clips per phrase. It mixes at equal pre-gain RMS, records exact offsets and
guards full scale. Each clip is followed by one second of silence.

Use the installed local `mvsep-mega-53` model through Studio's separation worker with target
`synth` and output directories `tune-separated` / `test-separated` next to the mix WAVs. Its raw
`synth.wav` is the input to the separated-stage evaluator. The scores compare the same aligned
performance and reference horizon. The clean stage excludes identical unedited cache WAVs.
Do not inspect test metrics before recording the chosen method. A refinement replay excludes the
exact target edit and state and compares the same existing trial library for both methods;
it does not reproduce adaptive VST trial generation. MFCC uses 40 triangular mel filters,
13 non-energy coefficients, a 2048-sample Hann window, and a 480-sample hop at 48 kHz.

The cache benchmark measures retrieval among the original case-specific candidate lists, not
the full current factory library. Factory categories are human metadata, not verified audible
instrument identity. The fresh render generator is independent of this cache replay.

The optional `--factory-ranking shared` mode changes only coarse factory retrieval: half
the baseline distance plus half the shared-activity spectral score. Its test replay keeps
the original fine-selection distance. The default stays at baseline because held-out clean
and separated top-1 retrieval did not consistently improve. The optional mode has
measured gains on mixed references. Neither mode changes render-cache keys, reload
comparisons or RMS validation. The song-candidate command copies cached VST3 preset states and WAVs into a fresh
directory, using the archived reference/MIDI pair. Its receipts explicitly mark fresh plugin
validation and human listening as pending.

## Round 2: separated-only multi-stem calibration

Use a completed Round 1 fresh dataset as calibration source only; it is not a new holdout.
The new deterministic 80-patch selection excludes all previously rendered source paths and
hashes. A supplementary Digital EP patch is included if it is outside the selection
(Arturia's comment identifies it as electric piano). Combine by verified artifact references,
not by changing the existing item receipts.

```sh
python -m research.synth_stem_benchmark OLD_FRESH_DATASET ROUND2 --render-heldout
python -m research.synth_stem_benchmark OLD_FRESH_DATASET ROUND2/tune \
  --split tune --accompaniment TUNE_BACKING_STEMS --model-job PRIOR_VERIFIED_MEGA53_JOB
python -m research.synth_stem_benchmark ROUND2/heldout-combined ROUND2/test \
  --split test --accompaniment TEST_BACKING_STEMS --model-job PRIOR_VERIFIED_MEGA53_JOB
```

The two backing directories must be different recordings. Each source contributes repeat,
single and complex edit takes. Seeded -6/0/+6 dB target-to-backing mixtures use batches of
24 clips, approximately 97 seconds each. Use the existing Mega-53 worker on every
`batch-*/job.json` under the shared heavy-model lock/queue; the job requests synth, keys,
digital-piano, piano, organ, bass, brass, strings, bowed_strings and bells. Do not change the
separator or the recordings. Retain its raw manifests and original outputs.

```sh
python -m research.synth_stem_rank ROUND2/tune --stage matrix
python -m research.synth_stem_rank ROUND2/tune --stage select
# Only after the frozen tuning receipt exists:
python -m research.synth_stem_rank ROUND2/test --stage matrix
python -m research.synth_stem_rank ROUND2/test --stage test --frozen ROUND2/frozen-ranking.json
```

The twelve score approaches compare the common synth output, general compatible output sum,
candidate category routes, best compatible individual stem, noise-floor-subtracted masked
spectral and envelope errors, fixed cepstral embedding, ridge-calibrated embedding and a
nonnegative pairwise ranker. Candidate categories are known catalog metadata, never the
query truth when scoring an unknown reference. Learned methods use source-group three-fold
out-of-fold calibration on separated tuning outputs only. The frozen selection prioritizes
simultaneous tuning top-1, top-5 and edited-key MAE gains over baseline, then top-1/top-5/MAE/rank.
The held-out evaluator rejects source path or source hash overlap. It records exact paired
rank/parameter errors and source-cluster bootstrap intervals; fixed-budget fine replay omits
the target edited candidate and duplicate state. It is not an adaptive full plugin search.


## Round 3: one-shot validation of the frozen separated ranker

The `separated_ranker_v1.json` configuration is the exact Round 2 exploratory fit,
committed with its SHA-256 before creating any Round 3 data. The independent evaluator
checks the immutable feature implementation and original normalization, and scores
only baseline, the frozen category route, and this ranker. No fitting or selection is
performed on this split.

```sh
python -m research.synth_stem_holdout ROUND3 --stage select \
  --prior PREVIOUS_SYNTH_EXPERIMENT PREVIOUS_RELOAD_EXPERIMENT
python -m research.synth_stem_holdout ROUND3 --stage audit-cache \
  --cache-root HISTORICAL_CACHE --cache-receipt PREVIOUS_SYNTH_EXPERIMENT/cached/verified-artifacts.json
python -m research.synth_stem_holdout ROUND3 --stage render
python -m research.synth_stem_holdout ROUND3 --stage validate
python -m research.synth_stem_benchmark ROUND3/heldout-eligible ROUND3/test \
  --split test --accompaniment INDEPENDENT_BACKING_STEMS --model-job VERIFIED_MEGA53_JOB
# Separate each job with the same model under the shared heavy-job queue and lock.
python -m research.synth_stem_rank ROUND3/test --stage matrix
python -m research.synth_stem_holdout ROUND3 --stage test
```

The exclusion receipt covers prior source names, paths, byte hashes, and complete
parameter map fingerprints from saved copies. The cache audit checks the archived
153 VST3 states used in the prior cache benchmark. Selection is deterministic and
recorded before rendering. The technical-eligibility step requires complete factory,
repeat, single-edit and complex-edit renders, and excludes prior or cross-source
parameter-state overlaps before any separation or ranking. At least 60 distinct
eligible sources with exactly three independent separated queries each are required.
The same installed Mega53 checkpoint and all ten raw outputs are required. Use a
backing recording never used in the earlier synth benchmarks.

The evaluator scores once, emits per-query, aggregate and per-category results,
and checks runtime ranker parity. Default acceptance requires a positive top-1
difference, source-cluster 95% paired interval entirely above zero, with no
decrease in top-5 or increase in edited-axis seed MAE. Otherwise the factory
default remains baseline and the frozen ranker is explicit opt-in.


The completed independent 72-source, 216-query Round 3 result retained the baseline:
top-1 173/216 for both baseline and ranker (paired 95% interval -5.09 to +5.09
percentage points); top-5 195/216 to 197/216 and edited-axis seed MAE 0.20840 to
0.19859. The plain category route regressed to 159/216 top-1. The ranker therefore
remains an explicit opt-in, not a changed default.
