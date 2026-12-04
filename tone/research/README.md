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


The historical 72-source, 216-query Round 3 result retained the baseline:
top-1 173/216 for both baseline and ranker (paired 95% interval -5.09 to +5.09
percentage points); top-5 195/216 to 197/216 and edited-axis seed MAE 0.20840 to
0.19859. The plain category route regressed to 159/216 top-1. The ranker therefore
remains an explicit opt-in, not a changed default.

The [re-audit](../../docs/accuracy-claims-corrections.md#pr-50) found that top-5
(95% interval −3.2 to +5.1 pp) and seed MAE (delta −0.024 to +0.002) are not
distinguishable from no change. One saved-column discrepancy for top-1 remains unresolved;
patch disjointness was not rechecked. Queries are clustered by preset/source.

## Render-in-loop parameter recovery

Create a new output root under external storage. The benchmark excludes all earlier
synth-tone sources, states and archived cache states, and stratifies independent
factory source identities by the requested edit group (15 tuning, 30 test).
Each source contributes a fresh unchanged candidate and an independently reopened
edited target. The six controlled edit families are oscillator engine/shape, filter,
ADSR/filter-envelope amount, LFO rate/wave/fixed-matrix destination, unison voice
mode/count/spread, and effect enable/controls. Unusable or duplicate states retain
failure receipts without substitution.

```sh
python -m research.synth_search_data DATA_ROOT PRIOR_EXPERIMENT_ROOT --stage select
python -m research.synth_search_data DATA_ROOT PRIOR_EXPERIMENT_ROOT --stage render
python -m research.synth_search_data DATA_ROOT PRIOR_EXPERIMENT_ROOT --stage prepare
```

Mixtures use different existing Slakh backing performances for tuning and test, with
guitar, bass and drums only, fixed SNR choices of -6, 0 and +6 dB, and one second of
silence between excerpts. Run each generated job through the default installed
Mega53 worker in Studio under the shared queue and exclusive heavy-model lock.
The resulting raw synth output is the only reference available to the search.
The clean target and exact edited readback are evaluation evidence only.

```sh
# Optional: populate first-probe cache from tuning factory presets without reference audio.
python -m research.synth_search_eval DATA_ROOT EVAL_ROOT --stage precache-tune
python -m research.synth_search_eval DATA_ROOT EVAL_ROOT --stage tune-objective
python -m research.synth_search_eval DATA_ROOT EVAL_ROOT --stage tune-budget
python -m research.synth_search_eval DATA_ROOT EVAL_ROOT --stage freeze
# Do not run this stage before the tuning-derived freeze receipt exists.
python -m research.synth_search_eval DATA_ROOT EVAL_ROOT --stage test
```

The independent factories in each split are ranked by the existing default score.
The original coarse ranking and reload gate are not modified by this evaluation.
The search screens legal axes around the retrieved state, combines promising
single-axis edits and performs sensitivity-guided coordinate descent. The score
floor comes from two independent seed reopens and the original seed render.
Each shortlisted finalist must improve on two additional fresh reopens, with
exact control readback and usable audio. Every trial uses the existing fresh
serialized-state render cache; no persistent-host approximation participates.

The preregistered objective ablation compares the baseline spectral/envelope
score, balanced hybrid and masked-spectrum-heavy hybrid at 36 trials. Both
hybrids include the existing multi-resolution spectral and envelope distance,
noise-floor-adjusted masked distances and a compact local cepstral embedding
(not a learned audio model). The best hybrid on tuning clean balanced distance
is compared at 36 versus 72 trials; the lower tuning delta wins. Edited-axis
MAE and smaller budget break ties. The held-out test uses only that frozen
configuration. The primary success criterion is a negative paired difference
in clean balanced distance with a 95% paired bootstrap interval entirely below
zero, non-increasing mean clean baseline and separated balanced distances, and
no failed fresh finalist readbacks. Parameter MAE (continuous normalized error,
categorical mismatch), all covered group errors, and clean-distance ratios are
reported separately. The ratio is a level-insensitive blind-comparison proxy,
not a human listening result.

The frozen test additionally runs the existing full 24-trial search as a fixed,
untuned secondary control on identical separated references and factory seeds.
This is not another tuning candidate. The per-item independent A takes are
shared, and an additional paired comparison reports legacy B versus adaptive B
with the same metrics and intervals. The primary acceptance gate remains the
retrieval-only comparison specified above.

## Cross-synth inverse tone matching

The cross-synth test extends parameter recovery to references that demonstrably
do not originate in MiniFreak. Freeze eight independent Slakh2100 Redux official
test songs (four synth lead and four synth pad, known aligned MIDI labels) and
eight fixed Surge XT 1.3.4 live-render recipes. Slakh is CC BY 4.0
([release](https://zenodo.org/records/4599666)); the
[Surge XT release](https://github.com/surge-synthesizer/releases-xt/releases/tag/1.3.4)
is GPL-3.0-or-later. The output-audio usage terms are described in the
[Surge FAQ](https://surge-synthesizer.github.io/faq/). Store the official downloaded
installer, extracted VST3/resources and license on external storage. Do not install
into the system or change the regular Tone or Studio environments.

```sh
python -m research.synth_cross_data CROSS_ROOT --stage select \
  --prior PRIOR_EXPERIMENT_ROOT --midi DATA_ROOT/performance.mid
python -m research.synth_cross_data CROSS_ROOT --stage slakh
# The paths below are the extracted installer payloads, not system installations.
env SURGE_DATA_HOME=EXTRACTED_RESOURCES HOME=EXTERNAL_PLUGIN_HOME \
  CFFIXED_USER_HOME=EXTERNAL_PLUGIN_HOME \
  python -m research.synth_cross_data CROSS_ROOT --stage surge \
    --plugin 'EXTRACTED_VST3/Surge XT.vst3' --license EXTRACTED_LICENSE
python -m research.synth_cross_data CROSS_ROOT --stage prepare --prior PRIOR_EXPERIMENT_ROOT
python -m research.synth_cross_eval CROSS_ROOT --stage bank-config \
  --prior-factory PRIOR_EXPERIMENT_ROOT/synth-tone/data-5.1.2
python -m research.synth_cross_eval CROSS_ROOT --stage precache-known
```

Source selection uses complete gates with at least a short following release
window and actual MIDI note-on velocities for the Slakh excerpts. Source note
controllers other than note gates and velocity are not recreated. The Surge
recipes record the live plugin settings and actual target WAV, not a guarantee
that a different host can reopen the Surge preset bytes identically. The
separated mixtures use different reused backing songs and the same unchanged
local default synth model, with all heavy jobs under the queue and exclusive
lock. Run every cross-synth mixture job through the existing Studio worker; then:

```sh
python -m research.synth_cross_data CROSS_ROOT --stage extract
# Run using the existing Studio environment and source, not Tone's interpreter.
MCOPY_ASSETS_ROOT=/path/to/installed/studio \
  PYTHONPATH=/path/to/checkout/studio STUDIO_PYTHON \
  /path/to/checkout/tone/research/synth_cross_transcribe.py \
  CROSS_ROOT/references.json CROSS_ROOT/predicted-notes.json --stage infer
python -m research.synth_cross_data CROSS_ROOT --stage estimated-midi \
  --note-receipts CROSS_ROOT/predicted-notes.json
# Optional reference-free factory renders for these fixed estimated performances.
python -m research.synth_cross_eval CROSS_ROOT --stage precache-estimated
# The existing metric environment supplies mir_eval, not NumPy/SciPy.
PYTHONPATH=METRIC_SITE_PACKAGES:/path/to/checkout/studio STUDIO_PYTHON \
  /path/to/checkout/tone/research/synth_cross_transcribe.py \
  CROSS_ROOT/estimated.json CROSS_ROOT/note-metrics.json --stage score
# Only after the original MiniFreak tuning freeze; no cross-synth fitting.
python -m research.synth_cross_eval CROSS_ROOT --stage test \
  --frozen EVAL_ROOT/frozen.json
```

The estimated MIDI condition uses the existing Basic Pitch ONNX synth-family
decoder (frame .20, onset .70, minimum ten frames), separating note estimation
from exact known performance. Predicted notes use a fixed velocity; a missing
usable transcription is recorded rather than replaced by the known MIDI.
The oracle best factory preset is the minimum clean balanced distance among
rankable renders of the unchanged default 48-candidate selection. It is an
evaluation-only privileged control, not used to seed adaptive search. The
normal retrieval control uses separated audio and the current default distance.
All three candidates are independently rendered twice after selection. Evaluation
for both MIDI conditions uses the same known-note clock, while the actual search
uses only its provided known or estimated MIDI and separated audio. Report
paired clean/separated distances, blind-proxy distance ratios, and transcription
note metrics (onset tolerance 50 ms, pitch tolerance 50 cents, offset tolerance
20% or 50 ms). Resample complete source patch clusters for the 95% paired
intervals (2,000 draws) so repeated Slakh patch labels do not inflate evidence.
The external `slakh-metadata-audit.json` records actual source patch identities
and verifies the original Slakh metadata hashes. No parameter ground truth
relative to MiniFreak exists for these non-MiniFreak sources. A distance gain
is evidence of acoustic approximation, not exact physical/control recovery.

The completed 2026-12-03/04 experiment passed the edited-MiniFreak held-out
gate (30 cases: clean balanced .23147 to .20770 vs retrieval and .23452 to
.20770 vs legacy full-24; edited-axis MAE .37726 to .32246). The fixed
balanced-72 policy also reduced aggregate cross-synth clean balanced distance
vs both retrieval and clean best factory, with known MIDI (.29967/.28910 to
.24618) and estimated MIDI (.31087/.29303 to .26290). All 32 cross conditions
completed with fresh independent evaluation reopens. No acoustic test score
was used for tuning. Slakh-only comparisons to the best factory were inconclusive;
the stronger Surge gains do not establish exact real-song synthesis or user
perceptual preferences. The detailed external REPORT.md retains paired intervals,
per-item evidence, note metrics, raw source/target/license hashes and limits.

## Real authored-part QC audition comparison

After Studio has frozen the corresponding five DI takes and three Out 3 sets, run this
report-only comparison from `tone/` in the existing Tone environment. Use the same external
root as the Studio experiment.

```sh
P="$HOME/Music/music-lab/tone/.venv/bin/python"
E=/Volumes/external/music/experiments/accuracy-20261203/real-gt-new
"$P" -m research.real_guitar_tone_gt "$E" --freeze
"$P" -m research.real_guitar_tone_gt "$E" --version 1
"$P" -m research.real_guitar_tone_gt "$E" --version 2
"$P" -m research.real_guitar_tone_gt "$E" --summary
```

The test uses the final balance captures, one fixed four-second window starting at 8 seconds
and distinct same-part P3 DI (middle pickup), excluding the known original P1 hash.
It uses the frozen v1 36-evaluation budget and v2 strong/three-start/200-evaluation policy,
with the existing selected FX model and measured cab library specified by the matcher
documentation. No reference is sent to an external service and no hardware is accessed.
The 28 non-reference scenes have design labels from the final Bank 7 document, not verified
per-capture hardware readbacks. The eight 7A reference scenes have acoustic scores only.
Switch-class, native-proxy name, single-mic and conditional nominal dial comparisons are
not proof of device, effect algorithm or dial equivalence. Per-item results are in
`tone-items.csv` and `tone-comparison.json`; `TONE-RESULTS.md` aggregates complete pairs.

## Real QC inverse tone recovery

This report-only benchmark uses the verified digital reamp manifest, not historical
full-chain scenes as training labels. It does not access the Quad Cortex. It excludes
repeat takes and harmonic probes, freezes whole-amp and independent knob-point folds,
and evaluates the existing profile lookup alongside training-only feature weighting and
ridge regression. The fixed amp-only AU bank permits unseen PCOM hypotheses; the
measured lookup cannot emit an unseen amp. The separate AU search calls the current
v1/v2 search functions on a frozen 24-row stratified subset.

Use the installed Tone interpreter without reinstalling it. Start a new output
directory on external storage. The accepted Nolly Crunch low AU receipt is in the
sweep directory's sibling `nolly-crunch-low-retry`. The registered historical-target
directories must already contain the archived renders from their respective evaluations.

```sh
experiment=/Volumes/external/music/experiments/accuracy-20261203
work="$experiment/qc-tone-recovery-new"
mkdir "$work"
python -m research.qc_tone_recovery "$work" freeze \
  --manifest "$experiment/qc-reamp/digital-v1/manifest.json"
python -m research.qc_tone_recovery "$work" run
python -m research.qc_tone_recovery_au "$work" bank \
  --sweep "$experiment/qc-reamp/resume-20261205/sweep"
python -m research.qc_tone_recovery_au "$work" search \
  --model "$experiment/guitar-fx/round2/models/selected-model.json" \
  --cabs "$experiment/guitar-tone-match-2/cabs-refined-3.npz"
python -m research.qc_tone_recovery_summary "$work" bank
python -m research.qc_tone_recovery_summary "$work" search
python -m research.qc_tone_recovery_transfer "$work" "$experiment"
python -m unittest tests.test_qc_tone_recovery
```

The corpus is 490 primary guitar crops. Check `frozen.json`, `items.json`,
`summary.json`, the AU-search receipts, paired bootstrap summaries and transfer
receipts. Search can be split over nonoverlapping `--shard` / `--shards` values and
resumed from completed per-item receipts. The verified loader checks capture
provenance and hashes. The four-second profiles tolerate small timing differences;
the +296-frame calibration is not a per-item exact offset. The knob grid has fixed
mid and anticorrelated bass/treble, so exact independent four-axis recovery is not
established. AU knob comparisons are nominal; the historical transfer compares
different-performance captured candidates, not an actual reopened hardware chain.
No hardware action, product default change or listening claim follows from these
results.
