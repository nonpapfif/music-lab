# Sources for effected-guitar transcription

Primary research and official documentation checked on October 31, 2026.
Subsets of Guitar-TECHS and EGFxSet are available locally. SynthTab remains a candidate.

## Data candidates

| Source | Available evidence | Required checks |
| --- | --- | --- |
| [Guitar-TECHS paper](https://arxiv.org/html/2501.03720v1), [site](https://guitar-techs.github.io/) | Notes, chords, techniques, excerpts, DI/amp perspectives, and per-string MIDI | Inspect label errors and temporal alignment; do not assume every effect combination is labeled. |
| [EGFxSet](https://egfxset.github.io/) | Real hardware effects with string/fret/pickup settings for individual notes | Limited performer/instrument diversity; summing separately distorted notes does not replace a distorted strum. |
| [SynthTab](https://synthtab.dev/), [paper](https://arxiv.org/abs/2309.09085) | Synthesis following tablature fingerings across guitar timbres | Check release terms and label format; measure the synthetic-to-real gap. |
| [GuitarSet](https://guitarset.weebly.com/) | Real acoustic performances with per-string notes and pitch contours | Inspect alignment and labels; acoustic data is not proof of electric-guitar performance. |

Record dataset, code, sample, and paper terms separately. Check the actual release before
using or distributing its contents.

## Signal model

- [DDSP](https://arxiv.org/abs/2001.04643) integrates signal-processing components with
  differentiable models; it does not establish effected-guitar transcription accuracy.
- [Guitar DDSP synthesis](https://archives.ismir.net/ismir2022/latebreaking/000046.pdf)
  studies string-conditioned acoustic-guitar synthesis. Preserve that scope.
- [Distortion harmonics and intermodulation](https://aes.org/publications/elibrary/elibrary-page/?id=19500)
  motivates summing strings before applying nonlinear drive.
- [Onsets and Frames](https://arxiv.org/abs/1710.11153) conditions frame predictions on
  onset information. Its piano results require separate validation for this project.

## Evaluation

[mir_eval transcription](https://mir-eval.readthedocs.io/latest/api/transcription.html)
compares pitch, onset, and optional offset. Standard tolerances are 50 cents, 50 ms onset,
and max(50 ms, 20% of reference duration) offset. Continuous pitch and event origin need
additional evaluation.

## Hardware recordings

[Neural DSP recording guide](https://neuraldsp.com/getting-started/using-quad-cortex-as-an-audio-interface)
describes simultaneous DI/wet capture and reamping. Check actual channel routing and
dry/wet swap settings before using the user's Telecaster and Quad Cortex as paired data.
