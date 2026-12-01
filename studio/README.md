# rearrange

## Role

Turn reviewed musical evidence into a playable band arrangement.

## Input

A recording timeline, reviewed layers or passages, a band lineup, and optional selected presets.

## Output

Performer assignments, part charts, practice audio, tone requests, and timed performance cues.

## Start Studio on the Mac

If this checkout already has a MusicCopyLab `.venv`, set `UV_PROJECT_ENVIRONMENT` and
`MCOPY_PYTHON` as shown in [Start the studio](usage.md#start-the-studio) before the first
`uv sync` or `uv run`. This keeps Studio's environment separate and preserves the Torch
packages used by Music Copy workers.

From this checkout with Python 3.12, uv and FFmpeg available, run:

```sh
uv sync --locked --python 3.12
uv run --locked python -m studio serve
```

Open <http://127.0.0.1:8765>. To verify startup, run
`curl -f --max-time 3 http://127.0.0.1:8765/api/profiles` from another terminal.
The library defaults to `runs/` and holds sessions, uploads, the audit log, and generated parts.
Sessions, uploads, audit logs, and generated parts from the old Compose setup are stored in its
`studio-data` volume, separate from the native `runs/` library.
Use `--data /path/to/library` to select another library and `--port` to change the port.
Use one Studio instance per library. Press Ctrl-C to stop the server and use the same library
path when restarting. The locked environment uses the sibling `stem-analysis` checkout as an
editable dependency. Both versions are identified by the Music Lab revision.

[Studio usage](usage.md) covers Music Copy and optional model setup. On macOS, use Python 3.12
on Apple Silicon for the optional `separation` extra.

## Existing stem separation jobs

Resume a saved instrument-map plan with the existing Studio CLI.

```sh
uv run --locked python -m studio separation launch --plan /path/to/separation.json
uv run --locked python -m studio separation status --plan /path/to/separation.json
```

`studio.py` routes these commands to the sibling stem-analysis engine. The plan's
`work_dir` contains `workflow.json`, worker logs, and the paths to the stored stems.
Follow the [runtime and restart instructions](docs/local-separation.md) and verify progress
with `status`. Use the documented Mac runtimes for MVSep and model workers.

## Read a prepared timeline

Run `uv run --locked python -m studio run /path/to/manifest.json /path/to/session-library --backend dsp`.
The CLI validates the bundle and preserves its prepared audio, exact grid, section map,
timing evidence and revision in the Studio source. An audio path still uses the existing entry point.
The arrangement and source JSON paths are printed on success. Run `make check` for offline checks.

Music Copy and Recording Timeline share the legacy FLAC encoder and signal measurements.
Music Copy also accepts an installed Recording Timeline package in its runtime and preserves
the source preparation behavior for that path.

## Arrange a DSP transcription

Use the `source.json` produced by [audio-transcription](../audio-transcription/README.md#results).

```sh
uv run --locked python rearrange.py /path/to/dsp-example/source.json \
  profiles/six-piece.json /path/to/arrangement
```

Keep the recording and stems available at the paths in `source.json`, which can be absolute.
The arrangement directory holds the score PDF and guide MIDI alongside the other exports.
