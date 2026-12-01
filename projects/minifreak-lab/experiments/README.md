# MiniFreak V experiments

This directory preserves experiment source under its run ID. The original run directories on
`/Volumes/external/MiniFreak` hold native preset states, MIDI, WAVs, models, results, deployment
manifests, and the complete source snapshots. Launch plists describe their original deployments.
Use the archived run paths for exact reproduction. Retain frozen inputs beside the archived code.

The first blind factory organizer reads an archived `heldout.mid` beside `a/organizer.py`.
Both blind programs read the archived `public.mid` beside `shared/core.py`. Copy `public/public.mid` and, where required, `private/heldout.mid` from the corresponding
archived case to those locations when running the repository version in an isolated workspace.
The frozen deployment uses its original source and input hashes for continuation.

## Continuous blind study

The installed deployment is
`/Volumes/external/MiniFreak/continuous-blind-20261122T023035Z`. Its registered LaunchAgent
`~/Library/LaunchAgents/local.minifreak.continuous-blind.20261122t023035z.plist` runs from `/`:

```text
/usr/bin/caffeinate -i /Users/elsholtzia/Music/tone/minifreak/.venv/bin/python -I -B -u /Volumes/external/MiniFreak/continuous-blind-20261122T023035Z/runner/continuous.py production
```

The LaunchAgent stopped on 2026-11-23 KST. Check its current status and the ledger for any
subsequent progress. The local `local-data/recovery/stopped.json` records the recovery point and
hashes. Verify database snapshots with `PRAGMA quick_check` on copies with their journals. The
existing runtime uses Python 3.12.15 and the local MiniFreak V VST3.

```sh
run=/Volumes/external/MiniFreak/continuous-blind-20261122T023035Z
py="$HOME/Music/tone/minifreak/.venv/bin/python"
"$py" -I -B -u "$run/runner/service_admin.py" status
"$py" -I -B -u "$run/runner/service_admin.py" verify
cat "$run/runner/status.json"
```

The external deployment matches the 21 Python hashes in its source manifest. Use its
`shared/core.py` for exact reproduction.
The active package links to its identical `match_features.py` and `match_midi.py` sources.
Before changing either active module, replace its package symlink with a copy. If changing
`match_midi.py`, point the Dockerfile and its build allowlist at that active copy as well.
The active preset reader also uses this codec through `_preset_codec.py`. Its catalog opens the
current SQLite library without the archived immutable flag. Keep the original codec file for
deployment verification and update the Docker copy if the active codec diverges.
The manifest's 22nd entry, `shared/init.native`, stays with the installed plugin input state.
`runner/status.json` and `runner/generation-state.json` record progress.
`datasets/synthetic-osc-v1/` contains bank manifests and data. Preserve `models/`,
`generations/`, `runner/service/`, and `runner/rollback/` for continuation and recovery. The
first submissions, holdout renders, and promotion decisions live under `generations/`.
The service logs are under `~/Library/Logs/MiniFreak/`.

`service_admin.py install` starts or resumes the original frozen deployment.
`service_admin.py stop` stops it and disables automatic start. Use those commands with the
original `run` and `py` variables for intentional maintenance. After a nonzero exit, the
LaunchAgent retries with a 60-second throttle. Recovery requires the mounted external
drive, matching source and runtime hashes, and at least 30 GiB of available external storage
to start new work. For a changed deployment, run and verify a separate pilot before cutover.
See the original `$run/RUN.md` for the blind procedure and promotion criteria.

## Bounded continuation of generation 7

The local benchmark project runs `local.music-learning.minifreak-g7` for the seventh
generation. Check the frozen manifest for the inputs, case list, render budgets, and
first-submission rules. Source and input hashes are retained with the local case records.

See the local `~/Music/local-learning/README.md` for execution and recovery.
[Live progress and formal result](http://127.0.0.1:3000/d/music-learning)

## Earlier experiments

| Run ID | Source and purpose |
| --- | --- |
| `20261119T111150Z` | `provenance/run_match.py` runs the original matcher. Restore the frozen phrase preparation from the archive. |
| `first-validation-20261120T041844Z` | `protocol/` retains transfer and comparison assembly. Restore the preparation, evaluation script, and diagnostics from the archive. |
| `oscillator-20261120T045253Z` | `protocol/pairs.py` compares archived candidates. Use the archived benchmark and frozen preparation files. |
| `osc1-texture-20261120T055118Z` | Use the archived oscillator texture trials and their fixed reference performance. |
| `pad-register-20261120T054106Z` | The archived `check.py` and the copied `filter/grid.py` test register and filter settings. |
| `pad-pitch-chorus-20261120T054753Z` | Use the archived pitch and chorus trials and their reference performance. |
| `dry-osc1-blind-20261120` | `run_blind.py` and `src/` host, train, infer, and score dry oscillator examples. |
| `blind-factory-20261121T163938Z` | `runner/run.py` with `a/`, `b/`, and `shared/` runs the earlier factory-only blind experiment. |
| `pretender-20261121T030559Z` | `src/match_run.py --phase evaluate` checks a sealed selection and exports the fit and holdout report and listening files. |
| `pretender-live-h8rZAMiRTTo` | Use the archived run for live performance analysis and phrase reconstruction. |
| `pad-rerank-20261122T023031Z` | `launch.py` reranks prior cases. `launch_eval.py` requires the archived evaluator and its frozen MIDI. |

The archived Pretender runs also hold the performance work directories, finished delivery,
and render-validation inputs. Keep the song-derived notes, bend curves, timing envelopes, and
automation with those runs. See [local add-on recovery](../../../docs/import-history.md#local-add-on-archive).

## Pretender synthetic checks

From the MiniFreak Lab component directory, run these against fresh output directories.

```sh
scripts=experiments/pretender-20261121T030559Z/src
python "$scripts/smoke_match.py" "$(mktemp -d)"
python "$scripts/transcription_selftest.py" --output "$(mktemp -d)"
```

The matcher exercises sealed selection and delivery using generated audio and the pinned
MiniFreak V factory Default state. The transcription check uses NumPy, SciPy, SoundFile, Mido,
and pretty_midi and generates its reference waveform, side inputs, and expected notes.
