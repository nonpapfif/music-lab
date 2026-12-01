# Guitar Transcription Lab

Develop transcription of effected guitar, including single notes and strummed chords.
Record performed notes separately from effect-generated pitches and repeats.

**Paused by the user on November 1, 2026.** All project workers are stopped. The local
checkout and environment are being retired after remote backup verification. Training
must remain stopped until the user explicitly resumes this project.

The prototype reduced one noise failure but did not achieve useful guitar transcription.
Generalization to held-out performances remains the main observed weakness. Original-song
accuracy, continuous pitch and effect-origin recovery have not been validated.

- [Final findings and stopped state](docs/pause-status.md)
- [Restore the environment, data and saved research state](docs/restart.md)
- [Private research archive](https://github.com/nonpapfif/guitar-transcription-lab/releases/tag/pause-2026-11-01-v2)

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

Keep datasets, environments, audio, weights, and run artifacts excluded from Git history.
The user-authorized pause backup stores research artifacts in the private release above.
Repository files, commits, and GitHub prose are written in English. User-facing conversation
and explanations remain in Korean.
