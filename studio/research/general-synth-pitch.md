# General synth pitch benchmark

This offline benchmark compares the legacy Basic Pitch synth path, the MiniFreak opt-in
ranker, and an event-level timing/register combiner. It does not replace or alter separated
audio. It uses the same note-onset and release measurements as the first [synth pitch
benchmark](synth-pitch.md), plus separate rows for the new synth engine and sound condition.

## Data

- Reuse the frozen Slakh2100 Redux validation/test keyboard and synth manifests from the
  transcription ground-truth benchmark. Song identities remain disjoint. GM 38/39 entries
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
The report there records exact source, model, and manifest hashes. No training or
selection sees the held-out metrics.

## Reproduction

Use fresh external destinations. From `tone/`, use the existing Pedalboard 0.9.22 runtime:

```sh
E=/Volumes/external/music/experiments/accuracy-20261203
D=$E/synth-pitch-2
P="$HOME/Music/music-lab/tone/.venv/bin/python"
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
export MCOPY_ASSETS_ROOT="$HOME/Music/music-lab/studio"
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
