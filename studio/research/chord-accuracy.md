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

The Slakh secondary benchmark reuses the separation worker's clean and live-like
renders and the official Redux all-source MIDI. The Hugging Face 30-second audio
excerpts are often **not** from the beginning of the song. Align their isolated
bass waveform against the corresponding full bass stem before extracting MIDI
labels. Reject correlations below 0.90. Label exact simultaneous pitch-class
sets; use X for ambiguous or unsupported sets, and N for empty sets.
These are symbolic labels, not human chord annotations. Segmentation here
includes the boundaries of these exact-match and ambiguous regions.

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

For additional manifests, copy the frozen selection and weights into a separate
result directory before evaluating. The per-item JSON records baseline and
candidate scores, score markings, and product mark equivalence. The summary
records macro mean, population standard deviation, wins/losses, and the paired
group-bootstrap percentile interval (5,000 replicates, seed 20261203).

The round report and provenance receipts live in the external experiment folder.
No audio, annotations, environments, or experiment outputs are committed.
