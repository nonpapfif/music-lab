# rearrange

## Role

Turn reviewed musical evidence into a playable band arrangement.

## Input

A recording timeline, reviewed layers or passages, a band lineup, and optional selected presets.

## Output

Performer assignments, part charts, practice audio, tone requests, and timed performance cues.


## Existing stem separation jobs

Resume a saved instrument-map plan with the existing Studio CLI.

```sh
uv run --locked python -m studio separation launch --plan /path/to/separation.json
uv run --locked python -m studio separation status --plan /path/to/separation.json
```

`studio.py` routes these commands to the pinned stem-analysis engine. The plan's
`work_dir` contains `workflow.json`, worker logs, and the paths to the stored stems.
Follow the [runtime and restart instructions](docs/local-separation.md) and verify progress
with `status`.

[Studio usage](usage.md) covers arrangement and other workflows.
