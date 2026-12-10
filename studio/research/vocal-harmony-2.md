# Mantra harmony candidates with abstention

`acoustic.mantra_harmony` is an opt-in report for separate lead and backing vocal
stems. It runs the frozen A1-default decoder from the
[backing-vocal harmony benchmark](vocal-harmony.md), fits Mantra voice shifts with
fit 0.35, and emits Mantra fields only when the confidence reaches a frozen threshold.
It abstains otherwise. Default transcription and vocal FX outputs are unchanged.

```sh
export MCOPY_ASSETS_ROOT="$HOME/Projects/music/music-lab/studio"
python -m acoustic.mantra_harmony lead.wav backing.wav out.json --key 7 --key-mode minor
```

`--backing-latency` shifts backing notes earlier; the AU renders used 0.055 s. The
report has `status` (`emitted` or `abstained`), `confidence`, `threshold`, the candidate
with its evidence, `mantra_fields` (null on abstention), and source hashes.

## Confidence and threshold

Confidence is `max(0, mode_margin) * minimum_fit`, where `mode_margin` is the chromatic
versus diatonic hypothesis score gap and `minimum_fit` is the weakest selected voice fit.
Most tuning errors were chromatic/diatonic confusions, so the mode margin carries most
of the signal.

Selection used only the prior tune split (120 stems and 30 separated Mantra configs,
15 vocadito singers). Six predeclared scores were compared with leave-one-singer-out
thresholds at target precision 0.70, 0.80 and 0.85. The product was the most stable
(LOSO precision 0.729, 0.731, 0.727). The threshold 0.2422 is the lowest tune
threshold with tune precision at least 0.80 (26 of 150 emitted, 0.808).

## Held-out evaluation

The gate was frozen before scoring (`vocal-harmony-2/gate.json` in the experiment
folder). Pass rules: pooled emitted exact-preset rate at least 0.70; paired gain over
schema-3 on emitted items with group-bootstrap lower bound above 0; emitted rate above
the ungated A1 rate with lower bound above 0; at least 10% emitted.

Replay:

```sh
python -m research.mantra_harmony_gate OUT.json \
  --predictions "$e/worker-final-test-stems-mantra.jsonl:stems" \
                "$e/worker-final-test-separated-mantra.jsonl:separated" \
  --presets "$e/worker-final-presets-test-stems/metrics.jsonl" \
            "$e/worker-final-presets-test-separated/metrics.jsonl"
```

A fresh `holdout2` split (vocadito tracks 3, 8, 17, 28, 31, 36, 38, 39; no tuning singer;
distinct seed) is built with the same renderer, truth builder and frozen decoder:
`--predictions holdout2-stems-mantra.jsonl:stems --presets presets-stems/metrics.jsonl`.

| Held-out set | n | Emitted | Gated exact | Schema-3 on emitted | Paired gain |
|---|---|---|---|---|---|
| Prior test, stems + separated | 168 | 27 | 0.741 | 0.259 | +0.481 [+0.227, +0.760] |
| holdout2, stems | 64 | 20 | 0.700 | 0.250 | +0.450 [+0.259, +0.733] |

Holdout2 intervals group its six singers. Emitted presets are almost all chromatic;
diatonic harmonies are mostly abstained on, and emitted diatonic cases were wrong.
The scorer rebuilds every candidate from stored notes and fails if any differs from the
stored prediction. Results and limits are in the experiment `REPORT.md`.
