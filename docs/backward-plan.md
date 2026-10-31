# Backward design for effected-guitar transcription

The final goal is to recover performed single notes and strums from effected guitar.
Record generated pitches and repeats separately. The user selected this distinction on
October 31, 2026. The input boundaries and development stages below are initial design.

## Requirements from final output back to inputs

| Stage | Required components | Evidence before proceeding |
| --- | --- | --- |
| 9 Output | Performed/generated events, continuous pitch, uncertainty | Evaluate origins separately and expose unsupported certainty. |
| 8 Independent validation | Reference notes, real wet audio, fixed splits, review tools | Check unseen performances, instruments, and effects. |
| 7 Event reconstruction | Attacks, releases, repeated picking, per-string timing, muting | Preserve strum timing; do not count echoes as new picking. |
| 6 Multipitch estimation | Concurrent fundamentals and continuous pitch | Recover weak chord tones without promoting harmonics/intermodulation to notes. |
| 5 Forward synthesis/effects | Strings, effect chain, tails, repeat timing | Explain wet audio without hiding incorrect notes behind flexible rendering. |
| 4 Baselines/models | Harmonic estimator, small multitask model, temporal tracking | Measure which components improve the same evaluation set. |
| 3 Labels | Events, contours, techniques, paired DI/wet | Inspect label quality and processing latency. |
| 2 Data/splits | Real recordings, reamping, synthesis, performance-level splits | Keep every transform/window from one DI in the same split. |
| 1 Reproduction | Isolated environment, hashes, versions, execution records | Reproduce inputs, configuration, and results. |

## Output semantics

Performed events need fundamental pitch, attack, release, continuous contour, and repicking.
Preserve a strum group ID and each constituent onset. Unpitched mutes/scrapes need separate
events. Emit string, fret, and direction only when supported by evidence.

Generated events need pitch, timing, and links to possible parent events. Distinguish
repeats, octaves, and harmonies. Do not list all distortion harmonics as score notes;
preserve those spectral components as signal evidence instead.

A note's release means the end of its performed sounding event, not necessarily finger
release. Wet tail termination is separate. Preserve raw seconds before beat quantization.

Record alternatives and reasons for uncertainty. Model scores and synthesis residuals
are not calibrated correctness probabilities without separate validation.

## Nonidentifiable inputs

A fully wet pitch shifter can remove evidence of the original pitch and shift amount.
An echo and a repeated performance can produce indistinguishable observations. Use effect
settings, alternatives, or uncertainty rather than forcing a unique dry performance.

Initially evaluate one guitar's wet signal. Mixed lead/rhythm stems and full mixes are
later conditions. Do not enforce a six-string limit on all sounding effect-generated pitches.

## Evaluation

Freeze development and final splits before choosing success criteria. Do not tune on the
final test. Report single notes, chords, and strums separately.

| Item | Measurements |
| --- | --- |
| Pitch/attack | Precision, recall, and F1 by arrangement. |
| Release | Joint pitch/onset/offset F1 and release error. |
| Fast events | Separate 10/25/50 ms onset results. |
| Continuous pitch | Cents error and voiced/unvoiced errors for bends/slides. |
| Common mistakes | Octave errors, harmonic false notes, missing chord tones, false repicking. |
| Origin | Performed/generated confusion and parent-link errors. |
| Uncertainty | Coverage and error among accepted events. |
| Cost | Real-time factor, peak memory, and storage. |

Use mir_eval's standard 50-cent pitch and 50-ms onset tolerances, with optional offset
max(50 ms, 20% of reference duration). These alone do not establish fast-strum quality.
[Evaluation tools](sources.md#evaluation).

Split by performer, guitar, composition/phrase, and effect equipment as appropriate.
Keep all wet variants/windows of one DI together. Report unseen chains/gain separately.
Inspect automatic MIDI errors, omissions, and latency against DI.

KICK BACK has no independently reviewed original-recording note labels here. Cover TAB,
rejected model outputs, and listening estimates are not original truth. Report its
resynthesis and listening judgments separately.

## Data requirements

Include single notes, repicking, dyads, power/open/barre chords, strum direction/speed,
velocity, active string count, palm mutes, dead notes, hammer-ons/pull-offs, slides, bends,
and vibrato. Record tuning, range, fingering, performer, instrument, pickup, and effects.

Capture the same performance as DI and wet. Check hardware latency without removing
intentional delay/reverb timing. Preserve tails, source hashes, label provenance, review
status, terms, and source links. DI alone does not automatically provide perfect truth.
Combine MIDI, isolated strings, controlled playing information, and review.

Public candidates include Guitar-TECHS, EGFxSet, SynthTab, and GuitarSet. Inspect structures,
labels, and terms before selecting small subsets. [Data sources](sources.md#data-candidates).
The user's Miyavi Telecaster and Quad Cortex can later provide personal DI/wet validation.
[Hardware guide](sources.md#hardware-recordings).

## Signal/model approach

Use short windows for attacks and long windows for harmonic structure. Preserve channel
and sample-rate metadata. Generate initial pitch candidates from harmonic groups and
continuity, and separately test weak fundamentals and strong harmonics.

The initial dictionary/NNLS baseline is a linear approximation, not a complete model of
distorted chords. Next, render candidate performances through constrained effect models
and compare multiresolution spectra. Penalize unnecessary notes/state changes. Do not
allow arbitrary synthesis flexibility to conceal incorrect transcription.

Sum strings before nonlinear drive. Separately distorted notes have different intermodulation.
[Signal-model research](sources.md#signal-model).

Estimate pitch activity, attacks, releases, and contours. Use temporal context for effect
origin/parent links. Start small and expand only against measured weaknesses. Fit widths
and losses on development data. Infer fingering after pitch; do not use convenient live
fingerings as a truth constraint. Preserve alternatives for equivalent strings/frets.

## Development sequence

| Stage | Work | Deliverable |
| --- | --- | --- |
| A | Fix semantics, label rules, and splits | Event/origin/strum definitions and fixed evaluation plan. |
| B | Inspect labels and DI/wet alignment | Quality and latency records. |
| C | Harmonic single-note baseline | Candidates, octave errors, runtime. |
| D | Dyads/chords/strums/drive | Missing tones, false notes, attack errors. |
| E | Learned and synthesis baselines | Controlled component comparisons. |
| F | Modulation/delay/reverb/chains | Repeat/tail attribution and external hardware evaluation. |
| G | Octave/harmony/pitch shifting | Origin links and uncertainty. |
| H | Real stems such as KICK BACK | Evidence-backed candidates and separate listening records. |
| I | MusicCopyLab integration | Audio CLI and event compatibility. |

This sequence stages verification; the final scope retains both single notes and strums.
The available Mac has an M4 Pro and 64 GiB RAM. Measure local pilots before scaling.
Environment and evaluation tools are available; prototype results and known failures are
recorded in the worker/audit documents. Label review, final accuracy, and completed
continuous-pitch recovery remain unresolved.
