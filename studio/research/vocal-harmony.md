# Backing-vocal harmony research

This benchmark evaluates NoteSpan-based backing-vocal candidates and Mantra
settings. It does not alter the Studio default transcription route. It is an
offline research workflow, not a listening-verified song arrangement.

## Data and runtime

Use a new external run directory and the installed Basic Pitch checkpoint.
Keep all recordings, AU renders, presets, metric results and environments
outside Git. The data builders verify the original archive checksums before
reading recordings. The choir sources are CSD (Zenodo 2649950), ESMUC (5848990)
and DCS (4608395); use only for research under their non-commercial licenses.
Vocadito is CC BY 4.0. Reuse the verified MUSDB18-HQ test archive or its
per-song CRC/SHA-256 receipts. Do not use the reserved backup holdouts.

Run from `studio/`:

```sh
export MCOPY_ASSETS_ROOT="$HOME/Projects/music/music-lab/studio"
export UV_PROJECT_ENVIRONMENT=/path/to/external/studio-venv
uv sync --locked
uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" mir_eval==0.8.2 PyYAML==6.0.3
python="$UV_PROJECT_ENVIRONMENT/bin/python"
run=/path/to/external/new-vocal-harmony
"$python" -m research.vocal_harmony_data esmuc /path/to/EsmucChoirDataset_v1.0.0.zip "$run/esmuc"
"$python" -m research.vocal_harmony_data dcs /path/to/DagstuhlChoirSet_V1.2.2.zip "$run/dcs"
"$python" -m research.vocal_harmony_data csd /path/to/ChoralSingingDataset.zip "$run/csd"
```

CSD has shared, manually labeled note boundaries and per-singer corrected F0.
ESMUC uses per-singer `.lab` notes and available F0 from the complete-take
files. DCS uses only the Quartet A and B Take04 LRX tracks with manual F0
and time-aligned score boundaries. Its room bleed and score-aligned labels are
not isolated human note-onset measurements. The two tuning data sources
are disjoint from CSD singers. DCS and CSD share a composition, so the
CSD summary also excludes Locus Iste. The 20-second nonoverlapping windows
have seeded lead/backing assignment and gains; the last available window can
be shorter (minimum eight seconds). Backing half-windows use 50 ms ramps.

The Mantra source renderer runs in Tone's own environment with the installed
AU and the existing Swift host. See `tone/README.md` for the host build.
The original Vocadito archive is independently checked. Render eight configs
per singer, including separate solo-voice renders and AU parameter readbacks.

```sh
# From tone/, with the separate Tone interpreter and the built AU host:
"$tone_python" -m research.vocal_harmony_renders /path/to/vocadito-full.zip \
  "$run/mantra" "$run/host" tune
"$tone_python" -m research.vocal_harmony_renders /path/to/vocadito-full.zip \
  "$run/mantra" "$run/host" test
# From studio/:
"$python" -m research.vocal_harmony_mantra_truth "$run/mantra" latency "$run/latency.json"
"$python" -m research.vocal_harmony_mantra_truth "$run/mantra" tune "$run/mantra-tune" \
  --latency "$run/latency.json"
"$python" -m research.vocal_harmony_mantra_truth "$run/mantra" test "$run/mantra-test" \
  --latency "$run/latency.json"
```

The latency calculation uses only the first three tuning singers. The
chromatic note labels use human note pitches plus the controlled shift;
diatonic note pitches use the corresponding solo AU output, with an adaptive
note-center margin and local normalized-autocorrelation refinement when broad
YIN does not find a pitch near the known register. Remaining unavailable
solo estimates have recorded fallback note indices and controlled predictions;
they are weaker truth than a directly measured pitch.
The controlled key is coverage of the annotated lead, not a song-key label.

## Tune and freeze

`vocal_harmony_eval tune` runs current Basic Pitch on the same audio as
the experimental decoders: A1 (lead-conditioned BP thresholds and local
fractional pitch), A2 (harmonic-salience pursuit), A3 (BP proposals verified
by harmonic salience). A4 uses the predominant pitch of the mixed vocal
in the single-stem condition. The mixed baseline uses the strongest BP
note as lead and excludes concurrent lead-like notes; it is a proxy,
not an invocation of the quantized phrase-level secondary-vocal route.

```sh
"$python" -m research.vocal_harmony_eval tune "$run/choir-tune.jsonl" \
  "$run/esmuc/manifest.json" "$run/dcs/manifest.json" --frozen "$run/frozen.json"
"$python" -m research.vocal_harmony_eval tune "$run/mantra-tune.jsonl" \
  "$run/mantra-tune/manifest.json" --frozen "$run/frozen.json" --latency 0.055
"$python" -m research.vocal_harmony_eval refresh-tune "$run/choir-tune-final.jsonl" \
  "$run/choir-tune.jsonl" "$run/esmuc/manifest.json" "$run/dcs/manifest.json" \
  --frozen "$run/frozen.json"
"$python" -m research.vocal_harmony_eval refresh-tune "$run/mantra-tune-final.jsonl" \
  "$run/mantra-tune.jsonl" "$run/mantra-tune/manifest.json" \
  --frozen "$run/frozen.json" --latency 0.055
```

Use the actual measured latency in a fresh experiment. From Tone, run
`research.vocal_harmony_presets` on the Mantra tuning manifest and predictions
with the verified schema-3 calibration. It scores actual serialized and
read-back Mantra presets, not just intermediate values. Its octave field is
centered at stored value 1; a scale shift of nine steps is encoded as
interval 2 and stored octave 2. The C-based key is transformed to the
serialized A-based key.

```sh
"$tone_python" -m research.vocal_harmony_presets "$run/mantra-tune/manifest.json" \
  "$run/mantra-tune-final.jsonl" /path/to/calibration.json "$run/tune-presets" \
  tune "$run/frozen.json"
"$python" -m research.vocal_harmony_eval summary "$run/tune-notes.json" \
  "$run/choir-tune-final.jsonl" "$run/mantra-tune-final.jsonl"
"$python" -m research.vocal_harmony_eval preset-summary "$run/tune-mantra.json" \
  "$run/tune-presets/metrics.jsonl"
"$python" -m research.vocal_harmony_eval select "$run/selection.json" \
  "$run/tune-notes.json" "$run/tune-mantra.json"
```

Model and fit selection maximize the minimum tuning improvement margin
across choir note F1, choir interval accuracy, Mantra interval accuracy,
exact-preset accuracy and the single-voice noninferiority margin.
The note and interval results use the same onset matching for both systems:
50 ms, 50 cents, no offset constraint; also the 20% offset rule and rounded
MIDI pitch. Frame F0 matching uses 50 cents and 10 ms frames. Entry/exit
uses 0.5-second boundary matching. Paired percentile intervals resample
song-window groups or Vocadito singers (2,000 replicates).

Before scoring test audio, prepare any separated mixtures and record their
hashes too. The `research.vocal_harmony_separate prepare` command takes a
MUSDB18-HQ test root, a new output, split and the manifests. It deterministically
selects a requested number by ID hash and uses disjoint sorted accompaniment
songs, equal vocal/accompaniment RMS and one-second silent batch gaps.
Run each `batch-*/` using `research.vocal_harmony_separate run` only while
holding the coordinator's exclusive separation queue lease. The run command
requires the current owner string and lease path. Use `collect` to create
separated truth records with the unmodified original labels and separator
receipts. The final freeze must contain one record per item ID.
`vocal_harmony_separate merge` attaches collected separation paths without
changing the clean paths or annotation labels. Use separate tune and test
manifests; include all original clean items, not just the separated subset.

```sh
"$python" -m research.vocal_harmony_separate merge "$run/final-test" \
  --clean "$run/csd/manifest.json" "$run/mantra-test/manifest.json" \
  --separated /path/to/collected-choir.json /path/to/collected-mantra.json
"$python" -m research.vocal_harmony_eval freeze "$run/frozen.json" \
  /path/to/final-tune-manifest.json /path/to/final-test-manifest.json \
  --selected "$run/selection.json" --latency 0.055 \
  --artifact "$run/selection.json" --artifact "$run/latency.json" \
  --artifact /path/to/calibration.json --artifact "$run/host"
"$python" -m research.vocal_harmony_eval test "$run/stems.jsonl" \
  /path/to/final-test-manifest.json --frozen "$run/frozen.json" --condition stems
"$python" -m research.vocal_harmony_eval test "$run/vocals.jsonl" \
  /path/to/final-test-manifest.json --frozen "$run/frozen.json" --condition vocals
"$python" -m research.vocal_harmony_eval test "$run/separated.jsonl" \
  /path/to/final-test-manifest.json --frozen "$run/frozen.json" --condition separated
```

The frozen selection, labels, audio paths, hashes and gates are checked
before every test pass. The scorer rejects tuning IDs in test mode and
rejects unstaged test data without a freeze. To reproduce one item, make
a new JSON manifest containing just its frozen truth path and use the
same test command; `replay-tune` permits the frozen settings on a tuning
item without reopening parameter search, including the Tone preset readback.
All output paths must be new.
`summary` and `preset-summary` write per-item CSVs and group-bootstrap
comparisons by condition, voice count, mode, octave and unison class.

The external run's `REPORT.md` documents the measured gate outcomes, exact
receipt paths, limitations and code revision. A research result is not a
product recommendation until the held-out gates pass.

## Frozen first-round result (research only)

At evaluation commit `36b0f20`, 85 held-out CSD clean excerpts improved
float-pitch onset F1 from 0.2595 to 0.2789 (paired 95% improvement interval
0.0127–0.0261). Concurrent interval accuracy improved 0.3586 to 0.3897,
and on 112 held-out Mantra renders improved 0.3133 to 0.3410.
Mantra exact preset readback improved 0.1339 to 0.4464; the single-voice
subset improved 0.3571 to 0.7143.

The result is not a product acceptance. On 60 separated CSD excerpts,
rounded-MIDI note F1 (0.1631 to 0.1488) and offset F1 (0.0548 to 0.0426)
regressed significantly. Separated Mantra degree accuracy also regressed,
despite an improved exact-preset result. On single mixed Mantra vocals,
onset F1 declined 0.1183 to 0.0981. Do not use this experiment as a default
decoder or a single-stem harmony recovery tool. The existing Studio and
Tone behavior is unchanged. Report and all frozen per-item/paired evidence:
`/Volumes/external/music/experiments/accuracy-20261203/vocal-harmony/REPORT.md`.
