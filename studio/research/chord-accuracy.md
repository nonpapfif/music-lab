# Chord recognition accuracy

Compare the symbols exposed by `ScoreMarkings` rather than counting raw per-stem
triad proposals. The harness runs the normal `AudioAnalyzer.analyze` path and
recomputes the unchanged note-grid harmony map to obtain the master baseline on
the same timeline, notes, and estimated key. The chord mark is held until the
next printed mark (also score without cross-bar carry as a sensitivity check).

The dataset manifest uses GuitarSet v1.1.0 microphone audio and the second chord
annotation, the semi-automatic transcription with manual verification. Use the
previous key-accuracy benchmark's player split: 00–02 train, 03 tune, 04–05 test.
The improvisation recordings have underlying accompaniment labels, not chord
transcriptions of a simultaneous ensemble. Separate accompaniment and solo
metrics; the same progression families recur across guitarists.

Use mir_eval 0.8.2 duration-weighted root, majmin, sevenths, overseg, underseg, and
seg, with exact interval intersections and standard out-of-gamut handling.
Tracks with no comparable chord durations are excluded from the corresponding
macro mean. The paired bootstrap resamples the 15 progression families, not
independent cells; the two test guitarists do not establish population-level
generalization.

Independent review found that transposition-normalized lead sheets form just
three distinct progressions, each repeated across the player split. The more
informative human result is a retrospective leave-one-progression-out benchmark
with each omitted progression excluded from both weight fitting and tuning.
The fold selections and results are recorded in the external review and
review-fixes directories. This is evidence for the refitting procedure, not
independent composition validation of the shipped frozen weights.

The Slakh secondary benchmark reuses the separation worker's clean and live-like
renders and the official Redux all-source MIDI. The Hugging Face 30-second audio
excerpts are often **not** from the beginning of the song. Align their isolated
bass waveform against the corresponding full bass stem before extracting MIDI
labels. Reject correlations below 0.90. Label exact simultaneous pitch-class
sets; use X for ambiguous or unsupported sets, and N for empty sets.
These are symbolic labels, not human chord annotations. Segmentation here
includes the boundaries of these exact-match and ambiguous regions.

For ensemble-specific tuning and independent confirmation, reuse the arrangement
worker's 12 validation and 24 test track IDs, first 12 complete bars. Obtain
the complete mix and the available source bass/drums from the pinned Slakh
mirror. The harmonic residual is mix minus bass and drums; this is an
aligned reference-derived stem, not a separation-model prediction. These tracks
are disjoint from the live-like excerpt diagnostic. Select ensemble settings
only on the 12 validation tracks; keep the single-stem/mix candidate frozen.
The validated ensemble route uses DSP note evidence. The auto/four-step
multi-stem comparison did not establish positive paired intervals. The product
therefore keeps the note-grid map for non-DSP inputs with multiple pitched
stems. Candidate-only research comparisons outside that route do not measure
the shipped product default.

## Repeat

Run from `studio/`, using a local experiment environment with Studio's runtime
dependencies, scipy, numpy, mir_eval, pretty_midi and pytest. The previous
tempo-key environment has these packages. Keep all data and caches outside Git.

```sh
BASE=/Volumes/external/music/experiments/accuracy-20261203
E="$BASE/chords"
PY="$BASE/tempo-key/venv/bin/python"
export MCOPY_ASSETS_ROOT="$HOME/Music/music-lab/studio"
export PYTHONPYCACHEPREFIX="$E/pycache"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1

"$PY" -m research.chord_accuracy guitarset \
  "$BASE/tempo-key/datasets/guitarset" "$E/guitarset-manifest.json"
for split in train tune; do
  "$PY" -m research.chord_accuracy cache "$E/guitarset-manifest.json" \
    "$E/guitar-cache-final" --split "$split"
done
"$PY" -m research.chord_tuning "$E/guitarset-manifest.json" \
  "$E/guitar-cache-final" "$E/tuning-final" --action tune --fit-model
"$PY" -m research.chord_datasets "$BASE" "$E"
```

Freeze the chosen selection, weights, and dataset manifests before test inference.
The tuning grid compares spectral harmonic suppression against the key ranker's
chroma, direct bass and key priors, seventh templates, transition costs, and a
small transposition-tied softmax classifier. Select the highest mean of macro
majmin and sevenths on tune data. No classifier is fitted on the test split.

```sh
"$PY" -m research.chord_accuracy cache "$E/guitarset-manifest.json" \
  "$E/guitar-cache-final" --split test
"$PY" -m research.chord_tuning "$E/guitarset-manifest.json" \
  "$E/guitar-cache-final" "$E/tuning-final" --action evaluate
```

For the ensemble route, compare bass/key weights, seventh biases, Viterbi
transition costs, the fixed GuitarSet classifier blend, and replacement versus
fill-only of legacy ensemble bars. Re-rank the leading validation candidates
using the exact score marking evaluation before freezing:

```sh
"$PY" -m research.chord_datasets "$BASE" "$E" --full validation
"$PY" -m research.chord_accuracy cache "$E/slakh-full-validation-manifest.json" \
  "$E/slakh-full-cache" --split tune
"$PY" -m research.chord_tuning "$E/slakh-full-validation-manifest.json" \
  "$E/slakh-full-cache" "$E/slakh-multistem-tuning" --action tune --multi-stem \
  --weights "$E/tuning-final/weights.json"
# Freeze the selection before running these independent test tracks.
"$PY" -m research.chord_datasets "$BASE" "$E" --full test
"$PY" -m research.chord_accuracy cache "$E/slakh-full-test-manifest.json" \
  "$E/slakh-full-cache" --split test
"$PY" -m research.chord_tuning "$E/slakh-full-test-manifest.json" \
  "$E/slakh-full-cache" "$E/slakh-multistem-tuning" --action evaluate
```

The publisher supplies McGill Billboard 2.0.1 LAB labels and 2.0 Chordino
features, but not the original audio. The optional feature-only check is not a
Studio waveform benchmark. It uses the first 100 unique artist/title entries
by SHA-256 of chart-slot ID, 250 ms cells, publisher bass/treble NNLS chroma
and the frozen single-stem decoder without an estimated key:

```sh
"$PY" -m research.chord_billboard \
  "$E/annotations/billboard/McGill-Billboard" \
  "$E/annotations/billboard-index.csv" "$E/tuning-final" "$E/billboard-proxy-verified"
```

The [McGill release page](https://ddmal.ca/research/The_McGill_Billboard_Project_(Chord_Analysis_Dataset)/)
links the data archives and documents the acquisition limitation. Isophonics
reference annotations are available from [its publisher](https://isophonics.net/datasets.html);
the corresponding commercial CD audio was not available for this round.

For additional manifests, copy the frozen selection and weights into a separate
result directory before evaluating. The per-item JSON records baseline and
candidate scores, score markings, and product mark equivalence. The summary
records macro mean, population standard deviation, wins/losses, and the paired
group-bootstrap percentile interval (5,000 replicates, seed 20261203).

The round report and provenance receipts live in the external experiment folder.
No audio, annotations, environments, or experiment outputs are committed.

## Round 2 note evidence

The experimental decoder in `acoustic/chord_refinement.py` blends admitted
note spans with spectral chroma, fits an optional 49-feature transposition-tied
model, and compares metric-aware switching, bar pooling, local keys, recurrence,
and segment-level quality and inversion hypotheses. The ordinary analyzer does
not select this experimental decoder. The unchanged spectral and legacy marks
are saved in each cache for a paired comparison.

From Studio, use the same metric environment and external asset root as above.
The external `chords-2/PLAN.md` prescribes the frozen progression-disjoint
GuitarSet folds, the separately selected four-step multi-stem route, and the
adoption gates. Rebuild the round-2 caches using `research.chord_accuracy cache`
with `--split train` or `--split tune` first, then run:

```sh
E="$BASE/chords-2"
"$PY" -m research.chord_aam "$E" --split tune
"$PY" -m research.chord_round2 "$E" --action tune
"$PY" -m research.chord_round2 "$E" --action extensions
# Freeze selections, weights, manifests and hashes before any test cache.
"$PY" -m research.chord_round2 "$E" --action test
"$PY" -m research.chord_idmt "$E"
```

The exact cache directory names, manifest variants (2- and 4-step grids),
commands and metrics are recorded in the external report. AAM uses the published
mix for DSP and a shared-gain sum of the verified isolated stems for the
multi-stem route when the mix is not the unscaled stem sum. It has triad-only
intended harmony labels. The IDMT probe uses the authored two-second
isolated-chord clock in consecutive fixed 60-second excerpts, not an estimated
beat grid. It rejoins the interval estimates and scores each original file
once. All non-guitar files are held out and not used for parameter selection.
The resource-only execution correction is recorded before any IDMT score.
None is a human-annotated live band performance. The new secondary metrics
include inversion-aware majmin, inversion-aware sevenths and tetrads.

Frozen held-out folds reproduce the round-one 42.64% majmin and 34.37%
sevenths baseline. Note-aware candidates reach 43.20% and 36.66%, but
the paired intervals are [-1.14, +2.33] and [-0.60, +5.42] pp. The DSP
fold guard drops 2.76 and 4.05 pp. The independent multi-stem auto Slakh
test improves 3.40 and 3.35 pp, both intervals crossing zero. AAM's
intended-triad majmin improves on both routes with positive intervals;
this does not override either failed primary gate. No new extension
passes the tuning 70%/30-second precision gate, and slash remains off.
All round-two settings and weights are therefore experimental rather
than shipped defaults.

The supplementary IDMT test covers ten held-out keyboard/synth files,
200 fixed excerpts and 11,520 annotated seconds. Majmin decreases from
88.77% to 87.92%; sevenths decreases from 86.50% to 83.47%, with paired
interval [-6.12, -0.52] pp for sevenths. This also does not support adoption.
