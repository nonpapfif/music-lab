# Music local learning

This macOS scheduler evaluates music-processing candidates against their current benchmark
baseline. Approved presets live in the evaluation store. The native Neural and MiniFreak work
has separate state and lifecycle.

## Execution

| Task | Launcher and entry point | Schedule |
| --- | --- | --- |
| Local benchmarks | `~/Library/LaunchAgents/local.music-learning.plist` runs `tick.py` with the uv-managed Python 3.12 in this directory | At login and every 45 seconds. One evaluator at a time. |
| Neural DSP scan | `~/Library/LaunchAgents/com.elsholtzia.neural-artist-preset-study.plist` runs the existing study in `~/Music/neural-preset-lab` | Continues the saved 920-job queue. |
| MiniFreak formal generation 7 | `~/Library/LaunchAgents/local.music-learning.minifreak-g7.plist` runs `minifreak_g7.py` with the pinned MiniFreak V Python environment and caffeinate | One generation with a newly sealed first-party factory target. |
| MiniFreak recovery | `~/Library/LaunchAgents/local.music-learning.minifreak-resume.plist` runs `resume_minifreak.py` against the existing external installation | Bounded recovery of bank 1000675. Keep its rolling controller disabled while the formal pool is exhausted. |

Run these from this directory to inspect or change the local benchmark service.

```sh
launchctl print "gui/$(id -u)/local.music-learning"
python3 learning.py status
launchctl bootout "gui/$(id -u)/local.music-learning"
launchctl bootstrap "gui/$(id -u)" "$HOME/Library/LaunchAgents/local.music-learning.plist"
```

A running local evaluator may finish its bounded execution and write a receipt after its supervisor
stops. A recovered supervisor reconciles that receipt before starting new work. An interrupted
evaluation without a receipt is recorded as blocked and its holdout stays consumed. Before
stopping the Neural service, suppress restart through launchd and use its existing checkpoint
procedure. Resume from its original launcher and storage. The MiniFreak recovery wrapper verifies
the frozen deployment and saved bank before starting.

## Candidate admission

Put a complete JSON request in `experiments/requests/` via an atomic rename. See the frozen first
requests for fields. Provide the baseline revision, candidate configuration, input and evaluator
digests, fresh stable source group IDs in `evaluation.holdout_groups`, minimum gain and
non-regression metrics. Use the same source ID across overlapping subsets and rerenders. Keep
the corresponding split and evidence provenance in the benchmark adapter. First-pilot requests
use the checked-in legacy registry. The scheduler checks both the requested holdout ID and
source-group overlap against prior development and consumed evaluation data in the same benchmark.

The Neural planner automatically checks its predeclared large-delta clipping hypothesis on the
development split and can seal a fresh batch. It caches a disqualified variant. Other streams
consume prepared requests and wait for a new qualified hypothesis and labeled holdout once their
queue is empty. Avoid reseeding the same problem solely to create another successful run.

The [benchmark adapter guide](experiments/README.md) lists the restore paths for the GuitarSet
beat-phase and recorded playback streams. Local evidence includes the real-recording request
manifests and the frozen development reports.


Each evaluator runs locally in a network-denied sandbox and writes inside its own job directory.
One controller evaluation runs at a time. Before starting a score recognition or explicitly marked native-render
job, the scheduler checks the Neural and MiniFreak launchers and defers the job while one is running. Candidate scores must clear the
declared gain and every guardrail. The adopted artifact is the benchmark preset for subsequent
comparisons. Hardware, plugin presets, and production project defaults are separate release scopes.

## Results and recovery

- Preserve `state/ledger.json`, `state/work/`, `state/presets/`, the request manifests and their frozen input data.
- Inspect `state/status.json` and `state/controller{,-error}.log` for runtime and decisions.
- Neural data uses the deployed study state and its external evidence tree. Job 0186's original
  partial evidence is archived under `state/neural-recovery/`.
- MiniFreak data lives under `/Volumes/external/MiniFreak/continuous-blind-20261122T023035Z`.
  Generation 7 resumes its prepared cases with an independently sealed source from the Arturia MiniFreak 49 factory bank, extracted from the
  signed 5.1.1 installer. The installed VST and frozen service code are the original V4
  deployment. Private provenance and case digests stay with the generation.
- The formal runner waits for the Neural supervisor to finish its current render and reach
  the existing knob-worker gate. It holds the readiness marker as
  `~/Music/neural-preset-lab/state/knobs-ready.paused-for-minifreak-g7`; completion or
  graceful stop restores it. After a forced termination, check the MiniFreak process first,
  then either resume the same job with `launchctl kickstart` or restore the marker by renaming
  it to `knobs-ready`. The benchmark scheduler also restores an orphaned marker after
  confirming that the native controller lock is free. A resume preserves sealed inputs and
  trials. The bounded job exits after its formal decision.

- The existing Prometheus and Grafana instance reads the status through the host probe. Open the
  [Music Local Learning dashboard](http://127.0.0.1:3000/d/music-learning).

## Verification

Run `python3 -B -m unittest -v test_learning` from this directory. A same-manifest resubmission
should yield `duplicate` without changing the ledger. The dashboard shows latest experiment
outcomes separately from the native recording and render progress.

The first learning results apply to their frozen benchmarks. Promotion on generated cases
does not establish real-track quality. Real vocal phrases, performer-confirmed arrangements,
and effects on actual instruments need their own evidence.

## Source checkout and local evidence

The `launchd/` files record this Mac's installed launch parameters. Restore absolute source and
Python paths before using them on a different host. Runtime databases, logs, imported corpora,
measured Neural evidence, and generated benchmark reports are stored on the local workstation.
Keep each frozen request bound to its original verified inputs and report digests.
