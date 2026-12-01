# Noise training and level information: paired factorial experiment

Approved on October 31, 2026. The primary comparison uses four arms and three shared seeds,
12 models total. Each model trains for 2,000 steps with fixed architecture, learning rate,
and decoder.

| Arm | Background loss | Level channel |
| --- | --- | --- |
| baseline | Disabled | Zero |
| noise_only | Enabled | Zero |
| level_only | Disabled | RMS dBFS |
| noise_and_level | Enabled | RMS dBFS |

## Controlled comparison

Every arm for one seed starts from identical weights. All models have three input channels
and the same parameter count. Keep two standardized spectral channels; toggle information
in the third. The level feature is 20 ms RMS in dBFS, not a gate that removes quiet audio.

Every step contains the same eight guitar and two background examples. Disabled arms mask
background loss without removing foreground examples. Enabled arms add 0.25 times the mean
background loss to mean foreground loss. Keep positive weights 20/50/50 in every arm.

Preserve single-note/strum synthesis and five effect modes. Apply the same -42 to 0 dB gain
augmentation to all arms. This baseline differs from the previous two-channel, fixed-level
baseline. SeedSequence(model seed, step, stream) determines foreground, gain, and background
streams independently, so toggling an intervention cannot change foreground draws.

## Fixed evaluation

Train on P1 and validate on P2. Generate 20 P2 guitar examples at 0/-12/-24/-36/-48 dB for
100 cases. Report origins, gain, and single/strum groups. Quiet metrics pool -24/-36/-48 dB.

Freeze 32 independent silence/white/lowpass/hum examples. They contain no guitar performance.
Report false notes by type and per minute; hum components are not labeled as played notes.

External development uses all approximately 72.5 seconds of P3 music01 DI and amp, with
235 source-MIDI notes. Process 16-second windows with 0.3-second context and combine events
whose onsets belong to each central window. Report 25/50/100 ms onset tolerances. These
scores are not directly comparable to the previous first-16-second evaluation. Keep
music02 reserved.

DI/amp energy-lag candidates were 2-3 ms. Record MIDI/DI energy-attack candidates in the
manifest, but do not treat them as reviewed alignment or automatically shift either source.
MIDI remains human-unreviewed; this is development evaluation, not listening/final testing.

## Schedule and interpretation

Run all four arms for seed 9301, then 9302, then 9303. Include a seed in paired statistics
only after all four arms finish. Save means, standard deviations, noise/level main effects,
and interaction. Do not automatically choose a model from one high score.

Judge noise reduction together with quiet-note recall and real-performance precision,
recall, and F1. Silence from a model that discards true notes is not an improvement.

After the primary 12 models, replicate the same four conditions with three new shared
seeds per block. Preserve primary results/models. This estimates reproducibility; it does
not accumulate training in one model or autonomously change architecture/loss/source.

## Execution and preservation

Use `scripts.research_service`; launchd runs `scripts.factorial_research`. Store results
under `runs/continuous/` and weights under `models/continuous/`. Save about every 60 seconds
and resume the same seed/step. Retain the first 12 models, four current arm models, and the
active checkpoint. Rotate logs and do not save every synthesized waveform.

The legacy worker stopped normally at 419,077 steps. Results, weights, source, LaunchAgent,
and hashes remain in `runs/archive/continuous-v1-20261031-184218/`. Do not load old weights
into a new input structure. Rollback requires the corresponding source/configuration too.

No new dependencies, remote AI APIs, LLMs, or scheduled Codex turns are used. Read saved
progress only when requested.
