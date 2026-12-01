# Automated pre-review simulation

The first fixed-model comparison completed on October 31, 2026. Results are not ready for
user listening review. Simulation completion, software checks, and musical acceptance are
separate outcomes.

## Coverage

- Apply 674 conditions in 27 families to four arms and three fixed seeds: 8,088 model inputs.
- Use 137 P2 notes, analytic harmonic signals, and synthesis with known event timing. P2 is
  existing development data, not an independent final test.
- Inspect 18 EGFxSet files: six each for Clean, RAT, and Digital Delay. Use published open-
  string pitch only; attacks/releases are unreviewed.
- Evaluate the four most recent completed arm models separately as well.
- Preserve the training worker, model/data versions, and reserved music02.

Families cover pitch range, missing fundamentals, duration, clip boundaries, repicking,
fast phrases, up/down strums, weak chord voices, drive/asymmetric clipping, close dyads,
palm mutes, clicks, legato, delay, harmonization/chains, detuning, chorus/reverb, continuous
curves, unisons, unfamiliar noise, stereo phase, PCM encoding, and sample-rate conversion.

Not every item has a unique discrete answer. Keep continuous pitch, unobservable origins,
and out-of-range notes explicit. Score simultaneous unisons as a pitch set without claiming
recovery of string multiplicity.

## Evaluator and decoder checks

Every reference self-matched perfectly. Feeding ideal reference activity/onset/offset heads
to the existing decoder still lost attacks in 15 cases:

- Twenty-millisecond notes and some fast repicking disappear under the three-frame minimum.
- Closely overlapping same-pitch repeats merge in effect chains.

These are limits of the target/decoder combination separate from learned accuracy. This
oracle test is not an upper bound on every possible network output.

## Fixed-model results

Values below are three-model mean F1 per arm, with 50-cent pitch and 50-ms onset tolerance.
Offset scoring additionally uses max(50 ms, 20% of reference duration).

| Input family | Baseline onset F1 | Noise-trained onset F1 | Noise-trained onset+offset F1 |
| --- | ---: | ---: | ---: |
| 137 DI single-note assets | 0.437 | 0.428 | 0.342 |
| Clean strums | 0.463 | 0.479 | 0.340 |
| Drive strums | 0.331 | 0.344 | 0.186 |
| Same-pitch repicking | 0.690 | 0.700 | 0.659 |
| Synthetic palm mute | 0.393 | 0.617 | 0.356 |
| Gain/SNR variation | 0.258 | 0.367 | 0.196 |
| Drive+shift+delay | 0.222 | 0.234 | 0.039 |

Noise-trained generated-pitch onset F1 was 0.042 in effect chains; repeat onset F1 was
0.271 in delay-only cases. Origin attribution and release tracking remain weak. Level
information has condition-dependent effects rather than an established universal benefit.

## Unfamiliar noise failure

The new 32 noise/silence examples total 64 seconds. Mean false notes across all origins
were 1,328.3 for baseline and 477.0 with noise training, a 64.1% reduction. The earlier
99.85% reduction applied only to the earlier fixed noise set.

Of 477.0 residual false notes, 476.7 came from 700-2200 Hz bandpass noise. White, brown,
hum, clicks, DC, and silence produced zero; pink noise averaged 0.3. Each type pools four
levels. These counts are not a false-note rate for real recordings.

## Inputs and integration

- Identical/opposite-phase stereo produced identical probabilities. Power-matched left-
  only input differed by at most about 0.00000084. Invariance does not prove correct notes.
- Whole versus windowed inference on 40 seconds of analytic audio had onset agreement F1
  0.938. Reference onset+offset F1 fell from 0.455 to 0.364 with windowing. Release stitching
  across boundaries needs improvement.
- Empty input raised IndexError. 100/300 ms inputs failed STFT overlap checks. External
  input handling needs explicit length validation/padding. Current two-second training
  examples are not interrupted by this issue.
- NaN/Inf inputs were rejected as nonfinite features.

## Nonidentifiable observations and missing capabilities

Construct identical waveform pairs with different causal labels: echoes versus repeated
samples, and an ideal fully wet octave shift versus a higher played note. Audio bytes are
identical while origin truth differs. A deterministic single-label answer cannot satisfy
both interpretations. Supply effect settings, alternatives, or uncertainty.

Preserve bend/slide/vibrato reference contours. The model does not output those curves.
Nearest active semitone distance is only an optimistic proxy, with multiple guesses also
counted. Some downward harmonizer notes fall outside MIDI 36-100; record that limit rather
than silently discarding them.

## Priorities before user review

1. Expand bandpass/noise-plus-guitar conditions and jointly check quiet-note recall.
2. Repair short-note/repicking decoding and representation of same-pitch events, measuring
   oracle and learned outputs separately.
3. Improve attack/release tracking and window stitching.
4. Add longer-context parent relations, continuous pitch, wider range, and uncertainty.

## Reproduction and continued execution

`scripts/pre_review.py` runs fixed simulations. `scripts/simulation_service.py` manages a
separate LaunchAgent that checks newly completed models using its own label, logs, and lock.
No LLM, remote AI API, or scheduled Codex calls occur. Identity mismatches fail explicitly.

```bash
.venv/bin/python -m scripts.simulation_service status
.venv/bin/python -m scripts.simulation_service stop
.venv/bin/python -m scripts.simulation_service start
```

Evidence remains under `runs/pre-review-v1/`: `manifest.json`, `oracle.json`, `summary.json`,
model reports/JSONL, and `integration-probes.json`. `review-package.zip` contains 16 failure
cases with input WAV, reference/predicted MIDI, neutral pitch/timing guides, and JSON. The
guides do not reproduce the effect timbre.

The initial run/source are preserved under `runs/archive/pre-review-initial-20261031/`.
After reducing unnecessary model copying, all 12 primary group results matched the initial
run. At this stage 34 tests, Ruff, formatting, and mypy passed. This does not establish
listening review or original-song accuracy.
