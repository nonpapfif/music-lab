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

**Correction (2026-12-04; [#49](../../docs/accuracy-claims-corrections.md#pr-49)).** The three
retrospective progression refits gain +1.0, +10.7 and +18.8 pp on majmin; they do not test shipped
weights on unseen songs. On the player-split rows oracle majority-chord majmin is 36.20%, candidate
43.40%; constant tonic root is 38.89% vs master 28.53%. The DSP multi-stem result uses 24 Slakh
tracks with MIDI-derived labels.

## Root evidence and change positions (2026-12-04)

`research/chord_roots.py` reuses the chords-2 caches without reanalysis. It fits a
transposition-tied root classifier (`acoustic/chord_roots.py`). The classifier reads spectral
and transcribed-note chroma and bass, plus their 1-, 3- and 8-beat context means.

Selection runs per progression-disjoint GuitarSet fold on train and tune data only. The options
are root weight, switch cost, key weight, regional key prior and a per-item harmonic-rhythm
phase prior. Actions are `verify`, `select` and `test`. `test` refuses to run without
`FROZEN.sha256` in the output folder.

Frozen held-out result, shipped marks as baseline:

- Pooled auto: root +3.05 pp [+1.53, +4.68], majmin +2.24 pp [+1.11, +3.66].
- Normal 4-step product grid: root +6.7 pp, majmin +4.4 pp.
- AAM published mix: root +6.7 pp, majmin +3.7 pp.
- One fold failed the frozen no-regression gate: fold 2 DSP root -0.59 pp [-1.02, -0.24].

The default is unchanged. This round provides a research harness and root evidence library, without a product caller.
