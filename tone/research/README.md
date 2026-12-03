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
