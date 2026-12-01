# Validation history

The local environment used Python 3.12.15, Pedalboard 0.9.22, and MiniFreak V 4.0.2.6369.
The installed Arturia presets and catalog were accessed read-only.

| Checkpoint | Confirmed evidence |
| --- | --- |
| 2026-11-07 | Parsed 469 native files and indexed 397 catalog presets. Rendered 30 comparison and draft WAVs. Checked finite samples, silence, and clipping at the shared playback gain. Ruff, mypy, and 7 tests passed. |
| 2026-11-09 factory audit | Verified 397 factory presets against the engine and 40 fields across four standalone-app samples. See the [audit record](factory-audit-2026-11-09.md). |
| 2026-11-09 JSON and map | Checked 469 unchanged reconstructions and archive members. Verified one standalone import sample. Ruff, mypy, and 15 tests passed. See the [JSON guide](readable-presets-and-distances.md). |
| 2026-11-09 tone supervisor | Ruff, mypy, and 36 tests passed. The fixed calibration recorded 192 successful cases. All four fixed single-attribute prompts produced measured drafts. |
| 2026-11-09 additional tone checks | A separate dark, slow-attack bass request passed both measured attributes at both pitches. The [portable output reconstruction check](/Users/elsholtzia/Music/minifreak-lab/outputs/tone-additional-acceptance-20261109/portability.json) passed. |

The tone supervisor reached `complete` after its
[independent review](/Users/elsholtzia/Music/minifreak-lab/outputs/tone-run-20261108t172550z/jobs/10e4dbb737b141a982150f0ac3307a12/review.json)
approved the exact source and evidence. Of 28 family/intervention comparisons, 22 supported a
direction and six remained inconclusive. The
[additional review](/Users/elsholtzia/Music/minifreak-lab/outputs/tone-additional-acceptance-20261109/review.json) separately approved
portable reconstruction and the fixed two-attribute request. The
[tone guide](natural-language-tone.md) links the calibration and generated examples.

The runtime is preserved in Git commit `500668c9989151e1ba11be5583bba78a7ed41f41`.
The approved supervisor source digest is
`4fe535f7f18f17a6a59fa174430030d55dff873f0f1e2583705a686338d52c28` and its evidence digest is
`384d7c5ab263f39af35d4a0fd716c61c19319ac58a0585d61e1a2a93f8a00fca`.
The source digest includes frozen local test fixtures and differs from the Git tree hash.
The additional review binds runtime file hashes to that Git commit and the frozen source.
Local run artifacts and Korean learning notes remain outside Git.

The host required a controller-state refresh after setting `preset_data`. On this installation,
the 8192-sample buffer produced silence and the 512-sample buffer produced output. Standard
draft renders use 48 kHz and a shared preview gain of 0.25. The calibration uses a separate
[fixed measurement protocol](tone-milestone.md).

Listening approval, the Python editor window, real-time audio and MIDI monitoring, hardware
transfer, and compatibility with other plugin versions remain separate validation tasks.
