# Neural DSP artist preset study

The development source here carries the baseline and knob workers, native AU host, queue
supervisor, inventory and preflight tools, and Logic builders. The installed service owns the
fixed preset queue. Its live progress determines the next job and available baseline. The local
`local-data/recovery/stopped.json` records the source hash and resume files for the stopped
2026-11-23 KST snapshot.

## Inspect the installed study

```sh
live="$HOME/Music/neural-preset-lab"
label=com.elsholtzia.neural-artist-preset-study
launchctl print "gui/$(id -u)/$label"
cat "$live/state/progress.json"
tail -n 20 "$live/state/controller.log" "$live/state/controller-error.log"
```

The launcher is `~/Library/LaunchAgents/com.elsholtzia.neural-artist-preset-study.plist`.
The reference copy in this directory records its installed settings. The launcher runs
`~/Music/neural-preset-lab/.venv/bin/python ~/Music/neural-preset-lab/supervise.py` with
`~/Music/neural-preset-lab` as its working directory. macOS restarts the job after an unsuccessful
exit with a 40-second throttle. The observed runtime is Python 3.12.15, Pedalboard 0.9.26,
NumPy 2.5.5, SciPy 1.18.1, and soundfile 0.14.0.

The historical preflight manifest is `$live/state/release.json`. The deployed `supervise.py`
and `worker.py` have changed since that manifest was written. The deployment and this development
copy need separate fingerprints. The two local imports of `neural_preset.py` resolve to the
Quad Cortex Tone project in this copy.

## Run an isolated worker

Run from the Quad Cortex Tone root. The example opens an installed Cory Wong X preset and writes
new files outside the active result tree.

```sh
live="$HOME/Music/neural-preset-lab"
work=$(mktemp -d)
"$live/.venv/bin/python" -B neural-preset-lab/worker.py "$live/jobs/0001.json" "$work/render"
```

`worker.py` saves `evidence.json` and comparison WAVs in `$work/render`. A successful result has
`status` equal to `complete`. The local test completed both the baseline and knob workers
for job 0001. `knob_worker.py JOB_JSON BASELINE_EVIDENCE OUTPUT_DIR` takes
that evidence and writes its own `evidence.json` and knob comparison WAVs. For the Tim Henson X
native hosting path, build the local executable with
`xcrun swiftc -O neural-preset-lab/native_render.swift -o neural-preset-lab/native_render`.

Use fresh output directories for checks with the development workers. Resume saved knob studies
with the recorded worker generation because direction recovery checks worker and baseline hashes.
Development evidence also records the hash of the loaded `tone_common.py` helper.

The Logic builders expose their inputs with `--help`. Run the deployed scripts from
`$live/logic-build/` with the existing Python environment to use the local queue and two-track
`template.logicx`. `build_projects.py OUTPUT --plugin 'Archetype Cory Wong X' --limit 2`
creates a two-track preset-only Logic project and a serialized state report in OUTPUT.
`add_comparison_audio.py PRESET_PROJECTS OUTPUT` embeds a common DI comparison.
For local development, place `queue.json` and `logic-build/template.logicx` from the saved run
next to the respective development code. Place `phase-labels.json`, `result-template.txt`, and
`status-template.txt` from the same run beside the view scripts. Open the produced Logic project
and verify its serialized state independently.

## Inputs, results, and recovery

- Preserve the five DI files under `~/Music/Logic/Miyavi Tele DI - Reamp WAV` and the matching
  installed effects and preset files under `/Library/Audio`. Each job checks its preset hash.
- Preserve `$live/queue.json`, `jobs/`, `state/inputs.json`, and the whole `state/` directory
  including `receipts/` and `knobs-ready`. Keep `preset-settings/`, `preflight/`,
  `logic-build/template.logicx`, `phase-labels.json`, and the two `*-template.txt` report templates
  with their source provenance.
- Preserve the output tree
  `/Volumes/external/neural-preset-lab/artist-presets-2026-11-22`. Each preset attempt contains
  its source job, evidence, WAV files, process log, knob study and rendered report where available.
  The queue resumes past receipts and can reuse the prior baseline for an unfinished job.
- For an intentional resume, check the external run ID, source preset hash and receipts, then run
  `launchctl enable "gui/$(id -u)/$label"` and
  `launchctl bootstrap "gui/$(id -u)" "$HOME/Library/LaunchAgents/$label.plist"`.
- For maintenance, disable automatic restart first with `launchctl disable "gui/$(id -u)/$label"`.
  Send `launchctl kill SIGTERM "gui/$(id -u)/$label"` to the controller. Its cleanup stops the
  child worker while preserving partial output and the receipt ledger. Unload the registration
  with `launchctl bootout "gui/$(id -u)/$label"` if it is still loaded. Verify the controller
  lock is free and the service is unloaded.
