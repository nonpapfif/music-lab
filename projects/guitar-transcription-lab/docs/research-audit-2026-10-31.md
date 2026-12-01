# False-positive and training audit: October 31, 2026

Inspect saved models and controlled local comparisons without changing the original
training worker, configuration, or checkpoints. No packages or remote AI calls were added.

## Reproducible failures

### Noise-only input produces events

A fixed two-second white-noise signal at standard deviation 0.0001 produced 28 performed,
six generated-pitch, and 63 repeat notes. Digital silence and noise at 0.000001 produced
zero events in every origin.

Increasing noise from 0.0001 to 0.01 changes input level by 40 dB. Standardized features
had correlation 0.999951 and standard deviation approximately one in both cases. Absolute
level is largely removed. Every generated training example contains at least one picking
event; no complete no-note window is trained. Their joint contribution is a strong
hypothesis, not an isolated two-factor causal result at this audit stage.

Evidence: `controlled-inputs.json` and `feature-normalization-audit.json` under
`runs/audit-2026-10-31/`.

### Activity alone starts notes

The decoder accepts active segments at threshold 0.5 without an onset. It also ignores the
trained offset head. Select an onset-required candidate on the 20 synthetic cases only:
activity 0.5 and onset 0.3 gave the highest mean note F1 across three origins. No threshold
was chosen on the real recording.

Synthetic mean note F1 increased from 0.300 to 0.374. Real amp development results:

| Decoder | Matched | False | Missed | Note F1 |
| --- | ---: | ---: | ---: | ---: |
| Original activity-based | 32 | 96 | 24 | 0.348 |
| Onset required | 14 | 11 | 42 | 0.346 |

An onset requirement reduces false notes but discards too many true ones. Improve onset
estimation before applying the candidate. Disabling reattack splitting still left 96 false
notes in this model/window, implicating false activity more than excessive splitting.
The candidate was not applied to the running decoder.

### Octave and origin confusion

Construct 11 isolated P2 notes from open strings and fret 12; omit the source-MIDI-unmatched
asset. In clean input, six of seven wrong-pitch notes were +/-12 semitones from truth.
In drive, seven of nine were octave errors. Including wrong times, there were 10 and 11
false performed notes. Generated pitches/repeats also appeared despite absent octave/delay.

In the real amp window, 29 of 96 false notes matched octave intervals and 17 matched upper
harmonic intervals of concurrent MIDI notes. These are diagnostic candidates, not proof
that all 46 arose from physical harmonic confusion.

## Training and selection

Across 117 completed trials, Spearman correlation of synthetic selection score with real
amp F1 was -0.030. Synthetic performed-note F1 alone correlated 0.093. These are descriptive
statistics across mixed configurations, not a general claim about unseen songs.

The selection score equally averages frame and onset F1 across three origins on 20
sample-composed synthetic examples. It does not reliably identify strong real-performance
models in this record.

The old loop initializes a fresh model and optimizer every 2,000 steps. Total steps sum
independent trials, not accumulated experience in one model. From 1,500 to 2,000 steps,
mean synthetic gain was 0.0061 and about 59% of trials improved. Longer training required
a controlled real-performance check.

## Controlled training comparison

Reuse seed 104731, which produced the previous best real-window result. Keep width 24,
learning rate 0.001, batch eight, initialization, and generated batches fixed. Train each
arm continuously to 6,000 steps and inspect at 2,000/4,000/6,000. Only positive weights differ.
The two arms used 12,000 steps total, taking about 13 minutes 40 seconds.

| Positive weights | Steps | Matched | False | Missed | Amp note F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original 20/50/50 | 2,000 | 30 | 25 | 26 | 0.541 |
| Original 20/50/50 | 4,000 | 25 | 28 | 31 | 0.459 |
| Original 20/50/50 | 6,000 | 30 | 35 | 26 | 0.496 |
| Lower 4/10/10 | 2,000 | 25 | 29 | 31 | 0.455 |
| Lower 4/10/10 | 4,000 | 17 | 10 | 39 | 0.410 |
| Lower 4/10/10 | 6,000 | 15 | 13 | 41 | 0.357 |

The original 2,000-step result reproduced 0.541. Longer training did not improve this seed.
Noise-only false performed notes increased 16/40/58 and repeats 38/51/81 across its stages.
Lower weights reduced noise-only performed false notes to 2/0/5 but increased misses in real
performance. Neither change alone solved transcription. The running worker was unchanged.

[PyTorch positive-weight documentation](https://docs.pytorch.org/docs/2.11/generated/torch.nn.BCEWithLogitsLoss.html)
explains the recall/precision tradeoff. Weighted sigmoid output is not automatically a
calibrated correctness probability. Evidence: `training-comparison.json`,
`noise-comparison.json`, and `status.json`.

## Explanations not established as the primary cause

- YIN cross-checks of P1 138 and P2 137 assets found no median stable-pitch discrepancy over
  60 cents; median absolute differences were about 4.2 cents. This is not human review.
- DI F1 was also low at 0.331 versus amp 0.348, so amp timbre alone is insufficient.
- Local two-second normalization gave amp F1 0.349, providing little improvement here.
- Source MIDI remains unreviewed. The release warns of up to 100 ms signal misalignment;
  no arbitrary timing correction was applied. [Release](https://zenodo.org/records/14963133).

## Structural/data limits

An output directly sees 11 feature frames, about +/-0.236 seconds of waveform context
including the long STFT. Global mean/standard deviation couple all times statistically
but do not expose ordered events 0.3/0.6 seconds earlier.

Training note lengths are 0.18-0.7 seconds. Of 56 MIDI notes in the real window, five were
shorter than 50 ms, 12 exceeded 0.7 seconds, and nine exceeded one second. Actual strums,
mutes, and varied techniques are underrepresented.

Prioritize no-note data and preserved level, reviewed/expanded real development labels,
attack/release stability, and longer-context parent tracking. Measure each intervention
against false notes and true-note loss rather than merely increasing repetitions.

## Reproduction and limits

`scripts/audit_research.py` runs checkpoint diagnostics and the finite two-arm comparison.
It refuses to overwrite existing audit evidence. Preserve the old folder before rerunning.
The ignored run folder contains model/data hashes, configuration, and stage results.
The inspected synthetic-selected checkpoint was trial 38, step 1,800, distinct from the
real-window-best trial 2 final model.

Real evaluation uses only the first 16 seconds of P3 music01 and unreviewed MIDI. Music02
remains reserved. One seed does not establish general improvement. Listening, KICK BACK,
and continuous-pitch validation were not performed. At this audit stage, 22 tests, Ruff,
formatting, and mypy passed. Existing librosa/numba warnings remained; losses were finite.
