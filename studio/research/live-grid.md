# Live recording beat-grid accuracy

The live song-agent route now estimates a nonuniform beat clock before
separation, without changing the normal Studio recording path. A separately
installed CPU Beat This 1.1.0 final0 worker is preferred when available;
the multiband onset tracker is the model-free live candidate. Both abstain on
insufficient evidence, preserving the predecessor display clock as a last
resort. See [live timeline usage](../docs/recording-timeline-usage.md#live-recording-clock).

## Frozen benchmark

GTZAN recordings with human-corrected Beat This beat/downbeat labels, fixed 4/4
meter: 20 validation and 40 separate test tracks from the published artist/fault
filtered split. Reused external audio, labels and full hashes are recorded in
the [external report](/Volumes/external/music/experiments/accuracy-20261203/live-grid/REPORT.md).
The test cohort has two paired synthetic live conditions per source
(room, bleed, crowd, compression, mono crossfeed and either AAC or Opus) plus a
clean negative-control render. The model's upstream training excludes GTZAN.
The test does not establish actual audience/venue generalization.

Held-out mean event F1 (70 ms, no octave or time-shift correction):

| Live test, 40 tracks × two codecs | Legacy | Robust onset | Beat This cascade |
| --- | ---: | ---: | ---: |
| Beat | 0.548 | 0.737 | 0.813 |
| Downbeat | 0.111 | 0.230 | 0.537 |
| Correct metrical-level total continuity | 0.327 | 0.603 | 0.721 |
| Tempo within 4% | 30.0% | 68.8% | 80.0% |
| 120 BPM fallback display clocks | 36/80 | 5/80 | 5/80 |

Source-paired 95% bootstrap beat F1 gain: DSP +0.190 [0.091, 0.288];
cascade +0.265 [0.179, 0.353]. Downbeat gains are +0.119 [0.028, 0.221]
and +0.427 [0.265, 0.588]. Clean recordings explicitly routed through live
also pass the prospectively frozen noninferiority gates. Default studio
recording manifests are unchanged on all 40 clean test clips. The post-review
lead-in/outro projection correction reproduced all 120 predictions in each arm
and the complete scored summaries byte for byte. Five-second lead-ins and
seven-second outros now pass DSP bar validation and rehearsal score export.

The exact real KBS *A Long Walk* excerpt (original 64–124 s) previously fell
back to 120 BPM; the live methods report 79.127 and 78.947 BPM respectively.
Agreement on tempo, drum onset alignment, and successful downstream clock
propagation are evidence, not human downbeat labels. The model-free method
and model disagree on bar phase; use the model when available and review
downbeats in rehearsal.

## Reproduce

All commands run from `studio/` using a compatible existing Studio interpreter.
Use the separate Beat This runtime for model inference and mir_eval 0.8.2 scoring.
Do not reinstall the existing project environments. Choose a **new** external
output path and keep the frozen manifest and candidate selection on disk.

```sh
E=/Volumes/external/music/experiments/accuracy-20261203
D=/path/to/new/external/live-grid
B=/path/to/beat-runtime/bin/python
S=/path/to/studio-runtime/bin/python
M=/path/to/mir-eval-runtime/bin/python
mkdir "$D"
"$S" -m research.live_grid_eval freeze --manifest "$D/manifest.json" \
  --data "$E/tempo-key/datasets" --output "$D"
# Use split=tune first. Execute the loop separately with split=test only
# after freezing the candidate.
for split in tune; do
  "$S" -m research.live_grid_eval render --manifest "$D/manifest.json" \
    --split "$split" --output "$D/$split"
  "$B" -m research.live_grid_model --renders "$D/$split/renders.json" \
    --checkpoint "$MCOPY_ASSETS_ROOT/models/transcription/beat_this-final0.ckpt" \
    --output "$D/$split-model-raw.json"
  for method in baseline dsp cascade; do
    input="$D/$split/renders.json"
    test "$method" != cascade || input="$D/$split-model-raw.json"
    "$S" -m research.live_grid_eval "$method" --manifest "$D/manifest.json" \
      --split "$split" --renders "$input" --output "$D/$split-$method.json"
    "$M" -m research.live_grid_eval score --manifest "$D/manifest.json" \
      --split "$split" --predictions "$D/$split-$method.json" \
      --output "$D/$split-$method-score.json"
  done
done
# After the separately authorized test run:
"$S" -m research.live_grid_report --baseline "$D/test-baseline-score.json" \
  --dsp "$D/test-dsp-score.json" --cascade "$D/test-cascade-score.json" \
  --output "$D/test-summary"
```

Use the logged exact selected candidate hashes and test splits from the original
external report to reproduce that result. The optional neural runtime was
exercised using the already installed tempo-key experiment environment; the
fresh installation procedure is not part of the quality benchmark. Neither
separation audio nor original files are modified. The public benchmark
assumes a fixed four-beat meter; changing meter, unmetered introductions,
long stretches with little pulse, true live labels, and human listening remain
unverified.
