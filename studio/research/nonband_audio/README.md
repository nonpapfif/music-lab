# Non-band audio recovery benchmark

This offline research reuses the frozen 8 validation and 24 test tracks from round two of the
Slakh live-condition separation experiment. It evaluates the real model-separated audio path,
not MIDI-only source allocation. All source data, audio, cached activations, and receipts stay on
the external volume. The dated report is
`/Volumes/external/music/experiments/accuracy-20261203/nonband-audio/REPORT.md`.

## Run

From `studio/`, use the development environment, plus PyYAML for the dataset freeze
(the existing external separation evaluation environment includes it). Do not change the
installed model environments. Set the absolute paths explicitly.

```sh
export MCOPY_ASSETS_ROOT="$HOME/Projects/music/music-lab/studio"
D=/Volumes/external/music/experiments/accuracy-20261203
R="$D/nonband-audio"
python -m research.nonband_audio.dataset "$D/separation-sdr/round2" \
  "$D/arrangement-cover/Slakh2100_MIDIs/slakh2100_flac_redux" "$R/frozen.json"
python -m research.nonband_audio.evaluate "$R/frozen.json" "$R" --split validation --tune
python -m research.nonband_audio.bleed "$R/frozen.json" "$R"
python -m research.nonband_audio.replay "$R/frozen.json" "$R/candidate" --split validation --score
# Freeze the candidate settings before scoring the test split.
python -m research.nonband_audio.replay "$R/frozen.json" "$R/candidate" --split test --score
python -m research.nonband_audio.compare "$R/baseline/test-scores.json" \
  "$R/candidate/test-scores.json" "$R/residual-paired.json"
```

Use the same replay command from a code snapshot of baseline 40713b1 with this evaluator
available to produce the baseline output. Reuse saved inputs only after verifying their
recorded SHA-256 identities. Use new output directories for new candidate runs.

The measured changes cover the Basic Pitch residual decoder, named strings/brass/woodwind
decoders, and pitch-specific bleed and overlapping-family attribution checks in Studio analysis.
Existing score sources and stem audio defaults are unchanged. The raw stem CLI uses the decoder but does not compare other stems.

`family_references` uses the round-two live rendering functions from the separation research
checkout (recorded revision in REPORT.md), verifies the reconstructed pre-codec mix, and
measures joint family projections. This is a stage diagnostic, not a separation-quality claim.
`stage_summary` evaluates individual output note recovery with the legacy decoder; matching
one output against one family is an oracle diagnostic only. It does not establish automatic
family identity. `timbre` evaluates a leave-one-validation-track-out isolated-note harmonic
prototype classifier; it is not a product model.

To render additional dedicated family outputs, use `separate` only inside an authorized
exclusive separation window; the shared queue and lock are external to this CLI. It uses the
installed Mega-53 worker, the frozen mixture, and explicit targets. `extra_manifest` verifies
complete output clocks and records hashes without modifying the original manifest.
`family_routes` evaluates alternative dedicated routes and note-level family attribution,
tuning only on validation. `combined_trial` selects combined routing and duplicate gates
on validation using the existing grid and allocator before a production replay.
`replay --route route.json` accepts a JSON dictionary of explicit source labels to frozen
separation-output keys. A generic synth output must not be represented
as pad evidence without an independent source label.

For a new evaluation, preserve track-disjoint tuning and test sets. Raw matching is one-to-one
within 50 ms and integer MIDI pitch (no offset requirement). Band-live evaluation additionally
reports pitch-class matching because legal arrangements may change octave. Unknown residual
estimates never receive exact-family credit. The benchmark checks physical staff attacks and
guitar/piano core retention, not a human-performed live sound or actual rehearsals.

**Correction (2026-12-04; [#54](../../../docs/accuracy-claims-corrections.md#pr-54)).** Actual
model-separated mixed audio is synthetic Slakh virtual-instrument audio with simulated live
conditions. No real backing vocals or human-performed recordings were tested. The 8/24 split checks
hold; F1 claims were not re-run in the validity re-audit.
