# Synth pitch hypotheses

## Scope and measured decision

This historical comparison retains #40 Basic Pitch synth admission (0.20/0.70/10) and
#47 release refinement within the Basic Pitch route. New model-assisted Studio synth
sessions select Tsumugi after the [prospective multi-engine panel](synth-panel.md);
`--no-tsumugi-synth` selects the historical comparator.
The ranker retains the same original admission thresholds. Use an
explicit `--synth-pitch-ranker` for identified MiniFreak synth candidate work only.
The selector considers the original pitch and ±12/±1 alternatives using independent harmonic
and attack evidence plus local register/model context; it does not uniquely identify oscillator
transposition or MIDI keys from audio. It can reject uncertain notes. A selected note retains
its original release unless the next corrected same-pitch onset requires a cap.

The fixed one-shot Slakh lead/pad test (32 stems) has raw onset+pitch F1 .2321→.2367 and
offset F1 .0678→.0838, but conditional register MAE 4.18→5.80 and final band-live onset F1
.1795→.1730. This fails the default promotion criterion. The independent 42-source
MiniFreak Round 3 clean cohort improves onset F1 .2484→.3244 (paired 95% interval of
the difference +.0334 to +.1191), offset F1 .0447→.0793 (+.0031 to +.0700) and
register MAE 6.44→4.35 semitones (-3.80 to -.54). On the same pitch-class matched reference
notes the register improvement remains (5.74→3.97, paired interval -3.37 to -.24).
With the known fixture tempo/downbeat and the same grid4 for both variants, the 42 clean
six-piece guide MIDI outputs improve onset F1 .2097→.2804 (+.0267 to +.1159), offset
F1 .0429→.0888 (+.0114 to +.0826), and conditional register MAE 6.63→4.95 (-3.27 to -.22).
Actual separated and raw mixture cohorts improve onset F1, but register intervals cross zero.
The two supplemental extreme detune/mono-glide probes do not improve. The option is not a
verified score; no general synth accuracy claim or automatic patch detection is made.

## Reproduction (external experiment assets)

All large inputs, reference MIDI, render receipts, checkpoint hashes and source splits are
outside Git. See the full report at
`/Volumes/external/music/experiments/accuracy-20261203/synth-pitch/REPORT.md`.
No model/environment installation is needed on the configured Mac. Set external caches and use
fresh output directories.

From `tone/`, recreate the original control probes, or the supplemental verified current
voicing probes. Use the installed MiniFreak V VST3 and Tone interpreter.

```sh
R=/Volumes/external/music/experiments/accuracy-20261203
D=$R/synth-pitch
P="$HOME/Projects/music/music-lab/tone/.venv/bin/python"
F="/Library/Arturia/Presets/MiniFreak V/Factory/Factory/Default"
"$P" -m research.synth_pitch_render "$D/probe-reproduction" "$F"
"$P" -m research.synth_pitch_render "$D/probe-voicing-reproduction" "$F" --verified-voicing
```

Original immutable probe receipts used for evaluation live at `$D/probes`; the explicit
voice-mode supplemental receipts are `$D/verified-probes`. Do not overwrite them.
From `studio/`, use the existing Studio runtime and the inherited Slakh and MiniFreak
manifests. Verify source/label hashes and use the baseline option state without the ranker.

```sh
R=/Volumes/external/music/experiments/accuracy-20261203
D=$R/synth-pitch
P="$HOME/Projects/music/music-lab/studio/.venv/bin/python"
export MCOPY_ASSETS_ROOT="$HOME/Projects/music/music-lab/studio"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$P" -B -m research.synth_pitch baseline "$R" "$D/reproduction-tune" --split tune
"$P" -B -m research.synth_pitch calibrate "$D/reproduction-tune" "$D/reproduction-fit.json"
"$P" -B -m research.synth_pitch baseline "$R" "$D/reproduction-test" --split test
"$P" -B -m research.synth_pitch evaluate "$D/reproduction-test" "$D/reproduction-opt-in"
"$P" -B -m research.synth_pitch arranged "$D/reproduction-opt-in" \
  "$R/score-loss/round2/test-source" "$D/reproduction-arranged"
"$P" -B -m research.synth_pitch baseline "$R" "$D/reproduction-round3" --split test --round3
"$P" -B -m research.synth_pitch evaluate "$D/reproduction-round3" "$D/reproduction-round3-opt-in"
"$P" -B -m research.synth_pitch_guides "$D/reproduction-round3-opt-in" "$D/reproduction-guide"
"$P" -B -m research.synth_pitch baseline "$R" "$D/reproduction-verified" \
  --split test --verified-probes
"$P" -B -m research.synth_pitch evaluate "$D/reproduction-verified" "$D/reproduction-verified-opt-in"
```

The calibration command rejects non-tune items. It fits the coefficients using the frozen
tuning data, and reports five-fold source-group cross-validation. The opt-in evaluator uses
the committed coefficients; no test adaptation. `summary.json` contains paired means,
sample standard deviation, item and source-group bootstrap intervals; per-item JSON contains
both candidate lists and note error attribution. Match exact integer MIDI and onset within
50 ms; for offsets also require error within max(50 ms, 20% of reference duration).
Separate timing-only assignment attributes octave, fifth, semitone and extra-layer proxies.
Conditional register error includes timing-matched same-pitch-class notes; the common-reference
measure compares the same notes matched in both conditions. Slakh MIDI labels sometimes differ
from the sounding octave; no ground-truth octave is changed. For final guide comparisons,
the original frozen Slakh tempo/downbeat/grid and unchanged profile are replayed.

Use `make check` for Studio verification. The regular default does not enable these hypotheses.
The evidence is synthetic audio rendered from known MIDI, not human-performed synth audio
or a listening/rehearsal review.

**Correction (2026-12-04; [#52](../../docs/accuracy-claims-corrections.md#pr-52),
[#40](../../docs/accuracy-claims-corrections.md#pr-40)).** The 42 new patches replay the same
five-note tuning phrase. Correct notes increase only 77 to 80 of 210 while total predictions fall
456 to 300; register MAE is conditional and excludes three clips. Historical baseline figures
used the retained #40/#47 decoder. A pre-#40-admission research replay was rejected as a default
because pooled onset and the full Slakh guides regressed. Reproduce frozen comparisons at the
recorded revision.
