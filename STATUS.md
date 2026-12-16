# Status

Lifecycle: active

## Current state

- Checkout `~/Projects/dev/music-lab`, default branch `main` (moved and renamed 2026-12-16, #144/#145).
- Accuracy suite green on 21/21 areas (`docs/accuracy-suite.md`; receipt
  `/Volumes/external/music/experiments/accuracy-20261203/accuracy-suite/runs/20261216T043054244436Z`).
- Improv player runs from the main checkout on :8461 (LaunchAgent `local.music-lab.improv`).
  Improv development belongs to the improvision chat (worktree `~/orca/workspaces/music-lab/improvision`).
- Running experiment: GPT-6.3 Astra video -> TAB, files in
  `/Volumes/external/music/experiments/astra-video-tab-20261216/` (frozen grader in `FROZEN.md`).
  `queue_astra2.sh` waits for Plus 5 h resets by itself; Dots, Neon and TabCNN runs are done.

## Next task

Finish the Astra video -> TAB report.
Done when `queue-astra.log` ends with `QUEUE-DONE`, `summarize.py` and `posthoc.py` tables are
sent to the owner in Korean, and one dated line is added to
`~/.agents/memory/gpt-6-3-astra-audio-test.md`.

## Open owner questions

- More agentic Astra video runs (each uses 30-48% of the Plus 5 h window)? Default: no; Dots covers that route.
- ChatGPT app Work mode test: needs the app window in front; waiting for the owner's timing.
- Drop the MSST vendor patch (upstream PR #285 merged): needs an OK to update `studio/vendor/msst`.
- Bass/keys C2 doubling: note-changing arranging decision (local-dev HUMAN-INPUT).

## Task type -> worker

| Task type | Worker | Reason |
| --- | --- | --- |
| Code change | Sonnet, effort high | routine implementation |
| Review of a change | different model than the implementer; Fable for large changes or the final pre-merge check | independent read |
| Broad review, research, many-file reading | Dots via `dots-offload` | own quota, parallel |
| Listening questions on audio | `agy` Gemini Neon high, one call at a time | audio input on its own quota |
| Accuracy suite refresh | lead runs it; needs a clean checkout and the heavy lock | gate decision |
