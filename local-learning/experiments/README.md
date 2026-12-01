# Benchmark adapters

The scheduler evaluates one frozen request at a time. A request binds the baseline settings,
candidate hypothesis, input hashes, evaluator identity, source groups, and decision thresholds.
The evaluator must remain paired and record both the incumbent's outcome and its repeat.

Keep each historical request with its recorded command and deployed checkout. To create a fresh
request for a generated benchmark, run `python experiments/freeze.py DRAFT OUTPUT` from
`local-learning/` with the adapter's Python environment. The draft's command must name the
intended interpreter and evaluator. The new request binds the evaluator and shared module hashes.

## Local evidence

Restore the following layout from the original workstation or its local backup before running
historical requests from a fresh checkout. Use the exact recorded file digests and machine paths.
Keep development reports, real-recording and preset group memberships, corpora, audio, and run
receipts in local storage.

```text
experiments/
  sealed-holdout-groups.json
  development/
  requests/
    recording-guitarset-clock-v1.json
    rehearsal-playback-v1.json
  specs/
    guitarset-clock.json
    rehearsal-playback-v1.json
    neural-cory-wong-0185.json
state/
```

The registry is the scheduler's allowlist and exposure record for older requests. Restore the
registry and ledger together when resuming, before starting launchd. Keep the input corpora at
their paths in the manifests. The original project directory is `~/Music/local-learning`.

## Benchmarks

| Adapter | Task | Inputs |
| --- | --- | --- |
| `recording.py` | Beat and downbeat estimation with sample-clock integrity | Programmatically generated rhythms |
| `guitarset_clock.py` | Beat phase with an optional published BPM | Local GuitarSet recordings and publisher annotations |
| `rehearsal.py` | Rehearsal alignment and rejection of unrelated audio | Programmatically generated timing cases |
| `rehearsal_playback.py` | Same-recording playback return alignment | Local recorded inputs with known transformations |
| `transcription.py` | Note onsets and releases against annotations | Programmatically generated MIDI and audio |
| `stem-analysis.py` | Bass leakage versus a genuine double | Programmatically generated timed stems |
| `score.py` | Recover pitch, duration, voice, ties and measures from scans | Artificial scores and the installed OMR runtime |
| `mantra_delay.py` | Reverb onset calibration | Previously measured local sweep |
| `neural_prediction.py` and `neural_followup.py` | Predict pickup feature transfer | Local Neural DSP measurement receipts |

The two real-recording adapters have a `--develop` mode. Use their original request,
their owning project's Python, and a fresh writable working directory. The scheduler handles
formal evaluation and tracks consumption and prior exposure. Check the development report's
SHA-256 against the request before trying to reproduce a frozen GuitarSet comparison.
The GuitarSet preset is scoped to beat phase with an available tempo, and the playback
preset to alignment of the same recording.

The launchd recovery tasks, source and state separation, and duplicate handling are described
in the [project runbook](../README.md).
