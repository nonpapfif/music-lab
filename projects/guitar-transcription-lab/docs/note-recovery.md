# Performance data and temporal note recovery

## Problem and first-stage scope

The legacy system trained on isolated-note composites. Its event decoder discarded runs
shorter than three frames and ignored the trained offset head. Broader development
simulations also exposed false notes on band-limited noise and weak performance on drive
strums and compound effects. More iterations of the same setup do not repair these causes.

This version first estimates performed discrete notes from actual clean or driven guitar
phrases. Effect-origin separation, continuous pitch, fingering and score quantization are
not implemented by this three-head model. Original annotations and contours remain
available for those later stages. No KICK BACK reference labels are introduced.

## Public source and split

Use [GuitarSet 1.1.0](https://zenodo.org/records/3371780), CC-BY-4.0, by Qingyang Xi,
Rachel M. Bittner, Johan Pauwels, Xuzhou Ye and Juan P. Bello. The preparation tool reads
selected mono pickup-mix and annotation ZIP members using HTTP ranges. It verifies each
ZIP member CRC and records local SHA-256 hashes. It does not download the large hexaphonic
archives or claim a whole-archive checksum match.

Thirty recordings contain about 15.72 minutes and 6,044 source notes:

| Split | Players | Lead-sheet IDs | Recordings |
| --- | --- | --- | --- |
| Training | 00, 01, 02, 03 | Funk1-114-Ab, Jazz2-110-Bb, Rock3-117-Bb | 24 |
| Development | 04 | BN2-131-B, Jazz3-137-Eb, SS1-68-E | 6 |
| Reserved | 05 | Not downloaded | 0 |

Both comping and solo versions are included. Split whole performances before cropping
or effects. The player and sheet IDs are disjoint. Different lead sheets can still share
standard harmonic progressions. The small subset does not establish broad generalization.

Exclude the known annotation-error recordings `04_BN3-154-E_comp`, `04_Jazz1-200-B_comp`
and `02_Funk2-119-G_comp`. See the source maintainers' [timing issue](https://github.com/marl/GuitarSet/issues/5)
and [duplicate-note issue](https://github.com/marl/GuitarSet/issues/4). No silent correction
of those files is made.

Keep raw JAMS, floating-point MIDI labels and original pitch contours. Training uses a
temporary nearest-semitone proxy. Compare each note's median source contour to its label.
The selected subset has 10 differences above 75 cents and 1,385 notes with a 10th-to-90th
percentile contour range above 50 cents. These flags are reported without rewriting labels.
They can reflect pitch motion or source-label problems. This check does not verify timing
or replace human review. Prepared notes are clipped to audio boundaries with counts saved.

## Event recovery

The new decoder accepts a supported one-frame attack, uses offset evidence, and separates
same-pitch reattacks. An onset without nearby activity does not create a note. Activity
edges can recover events whose onset lies before a crop. Thresholds are fixed development
choices: activity 0.5 and onset/offset peaks 0.6. They are not calibrated final-test values.

Short inputs are padded before STFT and trimmed to their original frame count. Empty and
nonfinite inputs fail explicitly. Overlapping inference windows use the absolute 220-sample
hop grid. Merge their probabilities before decoding, so events survive window boundaries.
Same-pitch overlapping voices still exceed this representation's multiplicity.

On the saved simulation suite, use the same ideal three-head maps for both decoders and
score only performed notes with discrete pitch. Exclude continuous curves and unsupported
pitch ranges. Across 666 eligible cases, the legacy decoder misses notes in 9 cases; the
new decoder misses notes in 0. This is an oracle representation/decoder check. It does not
measure the accuracy or noise resistance of a learned network. The earlier 15-case finding
included the three effect-origin heads and used the older plateau targets.

## Controlled model comparison

Both networks have the same frequency encoder and six residual temporal blocks. Each
block contains two three-tap convolutions. The local arm uses dilations `[1, 1, 1, 1, 1, 1]`.
The long-context arm uses `[1, 2, 4, 8, 16, 32]`. Parameter shapes and initial values match.
Onset and offset predictions condition the frame head during joint training.

At each step both arms receive the same four roughly four-second performance crops and
two noise crops for a paired seed. Crop starts align to the hop grid. Foreground transforms
include clean/nonlinear drive, low-pass tone filtering, optional randomized band-pass and
gain variation down to -42 dB. Negative examples include silence, white/pink/brown noise,
hum, band-pass noise and pops. Applying band-pass filtering to genuine guitar too prevents
the trivial rule that every band-limited signal must be background.

Evaluate six development recordings as clean, drive, band-pass guitar and quiet drive.
Report onset F1, onset-plus-offset F1, precision, recall and false notes per noise minute.
Use a smaller fixed subset every 500 steps and all six recordings after each 3,000 steps.
The first six trials pair seeds 61001, 61002 and 61003. Subsequent seed blocks replicate
the same conditions. Do not compare numbers directly to legacy scores from different data.

## Mathematical reconstruction probe

Rank pitch hypotheses by multi-resolution STFT magnitude distance. Controlled fixtures
provide timing and a known clean or drive forward effect. Use canonical P1 note timbres
to render candidates and P2 timbres as observations. Fit one bounded magnitude gain per
STFT resolution. Candidate pitches are the reference pitch and available octave/fifth
confusions; using the reference to form this diagnostic set is explicitly oracle-assisted.

The correct pitch ranks first in 44 of 46 single-note trials. This is hypothesis ranking
with known timing/effects, not autonomous transcription accuracy. For a clean six-note
strum, omitting a middle voice produces a slightly smaller distance than the correct chord.
For the driven strum the complete chord wins by a very small margin. Reconstruction alone
therefore cannot serve as a reliable correctness judge. Keep this probe diagnostic and
do not use it to automatically accept labels or promote a model.

## Local execution and validation

No new packages or model services are required. Both arms complete MPS forward/backward
updates, checkpoint round trips and overlapping nine-second inference in the local smoke
check. This is technical execution validation, not musical listening validation.

```bash
.venv/bin/python -m scripts.prepare_note_data
.venv/bin/python -m scripts.note_probes
.venv/bin/pytest -q
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/mypy scripts tests
```

`note_probes` reads the saved `runs/pre-review-v1/cases.json` and the existing P1/P2 banks.
Source data, audio, generated reports and models remain local and ignored by Git.
[Service controls and saved outputs](local-worker.md).
