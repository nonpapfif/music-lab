# Validation history

The local environment used Python 3.12.15, Pedalboard 0.9.22, and MiniFreak V 4.0.2.6369.
The installed Arturia presets and catalog were accessed read-only.

| Checkpoint | Confirmed evidence |
| --- | --- |
| 2026-11-07 | Parsed 469 native files and indexed 397 catalog presets. Rendered 30 comparison and draft WAVs. Checked finite samples, silence, and clipping at the shared playback gain. Ruff, mypy, and 7 tests passed. |
| 2026-11-09 factory audit | Verified 397 factory presets against the engine and 40 fields across four standalone-app samples. See the [audit record](factory-audit-2026-11-09.md). |
| 2026-11-09 JSON and map | Checked 469 unchanged reconstructions and archive members. Verified one standalone import sample. Ruff, mypy, and 15 tests passed. See the [JSON guide](readable-presets-and-distances.md). |
| 2026-11-09 tone supervisor | A frozen validation snapshot passed Ruff, mypy, and 34 tests. This checkpoint covers the test suite and a local plugin smoke test. The 192-case run, four measured final results, and independent review have separate acceptance gates. |

The host required a controller-state refresh after setting `preset_data`. On this installation,
the 8192-sample buffer produced silence and the 512-sample buffer produced output. Standard
draft renders use 48 kHz and a shared preview gain of 0.25. The calibration uses a separate
[fixed measurement protocol](tone-milestone.md).

Listening approval, the Python editor window, real-time audio and MIDI monitoring, hardware
transfer, and compatibility with other plugin versions remain separate validation tasks.
