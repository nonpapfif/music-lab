# General synth pitch benchmark

This offline benchmark compares the legacy Basic Pitch synth path, the MiniFreak opt-in
ranker, and an event-level timing/register combiner. It does not replace or alter separated
audio. It uses the same note-onset and release measurements as the first [synth pitch
benchmark](synth-pitch.md), plus separate rows for the new synth engine and sound condition.

## Data

- Reuse the frozen Slakh2100 Redux validation/test keyboard and synth manifests from the
  transcription ground-truth benchmark. The official Redux partitions are reused; one validation/test pair shares an underlying MSD song (see PR #40 audit). GM 38/39 entries
  in the cached song metadata are marked unrendered; do not substitute electric-bass
  stems and call them original synth bass sounds.
- Reuse the prior MiniFreak tuning/test, controlled stress, and independent Round 3 actual
  separation slices. Distinct patch sources remain grouped.
- Download the pinned macOS VST3 zip releases of [Dexed v1.1.1](https://github.com/asb2m10/dexed/releases/tag/v1.1.1)
  and [Surge XT nightly 5bc43b6](https://github.com/surge-synthesizer/surge/releases/tag/Nightly).
  Both engines are GPL-3.0; install nothing globally. Extract to external storage.
  Render 18 independently seeded patch/phrase pairs per engine per partition.
  The test-only human-MIDI synth bass renders reuse eight test-only Slakh bass note
  sequences with different synth patches. The new MIDI receipts preserve their pitches
  and timings to one millisecond; no claim that these are original Slakh synth-bass stems.
- A separate frozen mixture manifest selects one test patch per engine/category, adds
  prior multitrack backing at -6/0/+6 dB SNR, and invokes the pinned local Mega53
  worker for actual synth separation under the shared heavy-model queue.

The benchmark data and receipts are external:
`/Volumes/external/music/experiments/accuracy-20261203/synth-pitch-2/`.
The report there records exact source, model, and manifest hashes. Calibration uses designated
tuning rows; the repeated generator and phrases limit content-independent validation.

## Reproduction

Use fresh external destinations. From `tone/`, use the existing Pedalboard 0.9.22 runtime:

```sh
E=/Volumes/external/music/experiments/accuracy-20261203
D=$E/synth-pitch-2
P="$HOME/Projects/music/music-lab/tone/.venv/bin/python"
"$P" -m research.general_synth_render "$D/plugins/dexed/Dexed.vst3" dexed tune "$D/dexed-tune"
"$P" -m research.general_synth_render "$D/plugins/dexed/Dexed.vst3" dexed test "$D/dexed-test"
"$P" -m research.general_synth_render "$D/plugins/surge/Surge XT.vst3" surge tune "$D/surge-tune"
"$P" -m research.general_synth_render "$D/plugins/surge/Surge XT.vst3" surge test "$D/surge-test"
```

For the human-MIDI supplemental cohort, render each engine with
`--human-reference "$D/human-bass-frozen.json"` to its separate
`"$D/<engine>-human-test"` destination. The original manifest is frozen separately
from the rendered receipts, and contains the original MIDI hashes and source offsets.

From `studio/`, use the existing Music Copy runtime for YAML metadata inspection
and the Studio runtime for model inference and calibration:

```sh
export MCOPY_ASSETS_ROOT="$HOME/Projects/music/music-lab/studio"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
M="$MCOPY_ASSETS_ROOT/environments/musiccopy/bin/python"
P="$MCOPY_ASSETS_ROOT/.venv/bin/python"
"$M" -m research.general_synth_data "$E" "$D" bass
"$M" -m research.general_synth_data "$E" "$D" manifest
"$M" -m research.general_synth_data "$E" "$D" human
"$M" -m research.general_synth_data "$E" "$D" mixture
"$P" -m research.general_synth_pitch collect "$D/tune.json" "$D/tune-cache"
"$P" -m research.general_synth_pitch calibrate "$D/tune-cache" "$D/calibration"
"$P" -m research.general_synth_pitch route "$D/tune-cache" "$D/calibration" "$D/routed"
"$P" -m research.general_synth_pitch collect "$D/test.json" "$D/test-cache"
"$P" -m research.general_synth_pitch evaluate "$D/test-cache" "$D/routed/calibration.json" "$D/evaluation"
"$P" -m research.general_synth_pitch collect "$D/human-test.json" "$D/human-cache"
"$P" -m research.general_synth_pitch evaluate "$D/human-cache" "$D/routed/calibration.json" "$D/human-evaluation"
```

When authorized by the shared queue, run the pinned existing separation worker on
`"$D/general-separation/job.json"`, and release the exclusive lock. Then run
`research.general_synth_data "$E" "$D" separated`, collect the resulting
`general-separation/manifest.json`, and evaluate with the same frozen calibration.

The evaluator writes notes, metrics, and disagreement counts for each item; it reports
paired 10,000-draw percentile bootstrap intervals and song/patch cluster intervals.
Onsets must match within 50 ms and integer MIDI pitch must match exactly; offsets
also require max(50 ms, 20% reference duration). Register error is conditional on
timing-matched pitch-class notes and includes a common-reference comparison. Layer
counts are a proxy for overlapping ±12, 19, or 24 semitone extras, not a physical
oscillator identification. Mono/glide MIDI commands are not continuous bent-pitch labels.

Run `make check` in Studio and the focused Tone renderer test before accepting a change.

## Opt-in production route

Select `--synth-pitch-combined` on the Studio run or raw stem transcription command.
The earlier MiniFreak ranker remains an independent option; neither is the default.
The frozen 66 coefficients use only grouped tuning evidence. A pitch change requires
sufficient candidate confidence, both waveform and neural pitch support, and a 2.5-logit
margin against the original pitch. Weak candidate suppression and timing adjustment
are also enabled. The follow-up clip-level guard uses the 90th percentile of the best
legal logit (at least 1.5), retained fraction (at least .1), and median original note
duration (at most 1.0 s). Otherwise the original release-refined note list is returned.
The historical 118-item confirmation (shared generator and tuning phrase) measured onset
0.491→0.589 and conditional paired register MAE 2.870→2.546. The corresponding
common-reference register interval crosses zero. The opt-in keeps its original #40 admission
and release path even when the guard abstains; ordinary synth still uses #40 admission plus #47
release refinement. The rejected pre-#40 admission replay remains research-only. Other
instrument families and input audio are unchanged.

Reproduce the follow-up with `research.general_synth_pitch guard "$D/tune-cache"
"$D/routed/calibration.json" "$D/guarded"`. Use the frozen `fresh-slakh-tracks.json`
and `research.general_synth_data "$E" "$D" fresh-slakh`. Re-render each new synth engine
with `--seed-offset 40000` into `dexed-fresh-test` and `surge-fresh-test`, then run
`research.general_synth_data "$E" "$D" fresh-manifest`. Collect `fresh-test.json`, then evaluate
using `guarded/calibration.json`; do not use the preceding test metrics for selection.

The previously tested new-engine mixture was actually separated with the pinned Mega53 model in the
shared exclusive window. On 14 aligned separated slices, the guarded decoder increased onset F1
from 0.391 to 0.854 (paired cluster interval +0.328 to +0.586) and reduced paired conditional
register MAE from 2.995 to 0.857 semitones (interval -3.343 to -1.010). The separated slices reuse earlier test items; this is not new-content confirmation.
The clean Slakh scores and re-rendered human MIDI bass tests remain distinct from actual separated
plugin renders; the cached GM38/39 Slakh entries were unrendered. Human listening, real keyboard
performances and broader arrangement confirmation are still pending.

**Correction (2026-12-04; [#60](../../docs/accuracy-claims-corrections.md#pr-60),
[#40](../../docs/accuracy-claims-corrections.md#pr-40)).** Thirty-six Surge/Dexed renders from the
tuning generator account for 59% of the gain. Forty MiniFreak clips reuse the tuning phrase (correct
notes 93 to 92); Slakh loses 103 correct notes and lead/pad F1 is flat. The shared-reference
register interval is −0.492 to +0.025. Human-MIDI bass is sequenced MIDI rendered with plugins, not
human playing. Reproduce historical caches at the original recorded revision.
