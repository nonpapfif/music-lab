# MVSep API batch contract

The installed Music Copy Orchestrator skill provides the MVSep API contract in
`references/mvsep-workflow.md`.

From `studio/`, run these commands with the [Music Copy interpreter](music-copy.md#runtime-and-assets).
Use the same API plan and batch directory when resuming an existing batch.

```sh
python -m stem_separation.mvsep_batch prepare --work-dir /path/to/batch --plan /path/to/api-plan.json
python -m stem_separation.mvsep_batch launch --work-dir /path/to/batch
python -m stem_separation.mvsep_batch status --work-dir /path/to/batch
python -m stem_separation.mvsep_batch mp3 --work-dir /path/to/batch
```

Preparing a fresh batch writes `state.json` and rejects conflicting download paths.
The batch directory also contains `worker.log`, `worker.pid`, and the saved outputs.
To stop locally, verify the process recorded in `worker.pid` and send it TERM.
Already submitted provider jobs can continue. Restart in the same directory to use the
saved provider job IDs. New jobs require an explicit `--max-paid-jobs` allowance.
A duplicate launch while the worker holds the lock succeeds and reports `already_running`.
Check downloaded results with `status`.
