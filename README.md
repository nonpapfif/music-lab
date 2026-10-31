# Guitar Transcription Lab

Develop transcription of effected guitar, including single notes and strummed chords.
Record performed notes separately from effect-generated pitches and repeats.

The independent environment, public-data tools, prototype CNN, local training worker,
and automated simulation suite are available. The current experiment compares wide-band
versus matched-band noise training on actual GuitarSet performance phrases. A completed
frozen-model audit separates network errors from decoder-generated events.
Original-song accuracy and continuous bend/slide recovery have not been validated.

## Development scope

- Detect pitches, attacks, releases, repeated picking, chords, and strums.
- Preserve continuous pitch for bends, slides, and vibrato.
- Distinguish performed notes from distortion components, modulation, echoes, and tails.
- Link octave/harmony effects to candidate source events.
- Return alternatives or uncertainty when wet audio does not identify a unique performance.

The initial input is mono or stereo wet audio from one guitar. Multiple guitars and full
mixes require later evaluation that includes source-separation errors.

## MusicCopyLab integration

MusicCopyLab prepares recordings/stems and produces scores. This project estimates
pitches and events and owns training/evaluation. The initial interface will accept audio
and return events with timestamps in seconds. Fingering and beat quantization come later.

Existing KICK BACK materials under `/Users/elsholtzia/Music/MusicCopyLab/runs/` remain
read-only references. Cover TAB and rejected transcriptions are not original-song labels.

## Documentation

- [Backward design](docs/backward-plan.md)
- [Research and data sources](docs/sources.md)
- [Environment and evaluation tools](docs/setup.md)
- [Optional personal recordings](docs/user-input.md)
- [Local workers and status](docs/local-worker.md)
- [False-positive and training audit](docs/research-audit-2026-10-31.md)
- [Noise/level factorial experiment](docs/noise-level-experiment.md)
- [Pre-review simulations and known failures](docs/pre-review-simulation.md)
- [Performance data, event recovery and temporal experiment](docs/note-recovery.md)
- [Network/decoder error attribution and matched-noise experiment](docs/note-error-attribution.md)

Keep datasets, environments, audio, weights, and run artifacts local and excluded from Git.
Repository files, commits, and GitHub prose are written in English. User-facing conversation
and explanations remain in Korean.
