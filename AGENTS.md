# Music Lab

Use this guide for music development. Write user updates in Korean and project code in English.

## Reuse song evidence

1. Identify the artist, song, recording version, and requested section. Open or create
   `analysis/<artist>-<song>/<version>.md`. Check linked evidence and prior local project
   reports for gaps in the record. Match their source and time range before reusing findings.
   Keep original audio in place and store its path in the note.
2. If a gap needs audio analysis, ask Gemini only about that gap. Give it the record, existing
   evidence, exact source and time range, and the unanswered question. Use an audio-capable
   session with the clip actually accessible as audio. If you are Gemini, analyze the gap in
   the current session. See [README.md](README.md).
3. Append findings to the same record with section or timestamps, source paths, analyst, method,
   confidence, and reviewer. Mark report or code inspection as evidence review and credit the
   original analyst and method where known. Mark human listening status and unresolved questions
   explicitly. Attribute renders, measurements, model audio analysis, and listening separately.
   The requester updates the same record if Gemini lacks write access.

## Start from the running path

Start software changes with `$dev-supervisor` and apply `$project-standards` when available.
Use the steps below in every client.

1. Find the owning checkout in the [project map](README.md#code-and-results). Read its
   `AGENTS.md` and `README.md`. Trace the launcher, runtime, entry point, input and output
   contract, and downstream callers. Confirm the actual checkout and saved state of a live job.
2. Change only the requested behavior. Preserve existing CLI options, exit codes, manifests,
   the order of steps, and resume behavior. Verify through the normal entry point with a small
   representative input. Preserve originals, active jobs, and prior results.
3. For a quality change, compare against the baseline on the same excerpt and report the method,
   result, files, and pending review.

For benchmark work, see [local learning](../local-learning/README.md) and its
[evaluators](../local-learning/experiments/README.md). Reuse baseline receipts and preserve
reserved holdouts. Report benchmark scope and any pending review on real recordings or hardware.
