# Music Copy Lab

Local recording analysis and performance drafts for guitar, keyboard, bass, and vocals.
Drum notation is deferred. The default external-processing budget is zero, and run artifacts
are stored on the mounted Samsung T7 volume configured in `config.json`.

## Run locally

```sh
./mcopy run "Artist - Song" --input /path/to/recording.flac --parts guitar keyboard
./mcopy status RUN_ID
./mcopy resume RUN_ID
```

The default path prepares the recording, measures audio features, runs installed local
separation and note models, and produces a playable draft and review records. Use `--start`
and `--end` to select an excerpt. A supplied `--url` can acquire the recording online.
Song-name-only discovery needs an explicitly authorized external model call or a recording
selected through the chat source-finder workflow.

Use `--run-root /mounted/volume/runs` to select another destination and pass that same option
on `status` or `resume`. An unavailable `/Volumes` mount stops the run. Explicit temporary
folders can be used for offline tests. Code and model installations remain in this repository.

Use `--stem guitar=/path/to/guitar.flac` and `--stem keyboard=/path/to/piano.flac` for aligned
prepared stems. Stems must share the selected recording's timing and duration. Requested
formats are `musicxml`, `pdf`, `mid`, and `mp3`. PDF requires the installed LilyPond compiler.
The delivery ZIP contains the selected current artifacts and review metadata.

Vocal notation is reported as unsupported until a verified vocal note worker is available.
Machine drafts retain unresolved meter, instrument identity, essential-role, and effect
observations. A generated PDF or a model agreement score does not establish musical accuracy.
Read `review.json` for omissions, tuning limits, and the scope that needs listening review.

## Cost and recovery

OpenAI processing requires both `--allow-paid` and an explicit positive `--budget`.
MVSep new submissions require an explicit paid-job authorization on its own entry point.
That job count is independent of the OpenAI dollar budget. Saved remote jobs can be collected
without authorizing a new submission. A default local run cannot submit paid jobs.

Recovery checks recording identity, model configuration, and artifact hashes. Valid FLAC
outputs can regenerate missing MP3 files. Unknown remote submissions and inconsistent old
supervisor evidence require reconciliation before reuse. Preserve earlier run folders.

## Verification

Run `.venv/bin/python -m unittest test_audio_storage test_music_copy test_audio_export
test_separation_routing test_supervisor test_score_evaluation`. Run
`test_tabcnn_transcription` with `environments/muscriptor/bin/python`. Set
`MUSICCOPY_TEST_NATIVE_SANDBOX=1` for native macOS reference-isolation tests outside a parent
seatbelt sandbox.
The supervisor records tested source and input identities, uses separate implementation and
review jobs, and evaluates a frozen final candidate against a separately held-out excerpt.
See [test supervisor](docs/test-supervisor.md) for operational details.

The [requirements](docs/requirements.md) define the complete five-person target. The current
local reduction is an auditable starting point for musical review. Further verified layer
assignments, device-specific sounds, vocal notation, and rehearsal feedback remain part of
that target. Credentials stay outside this repository in `~/.config/secrets`.
