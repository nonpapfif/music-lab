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

`studio.py` routes these commands to the sibling stem-analysis engine. The plan's
`work_dir` contains `workflow.json`, worker logs, and the paths to the stored stems.
Follow the [runtime and restart instructions](docs/local-separation.md) and verify progress
with `status`.

[Studio usage](usage.md) covers arrangement and other workflows.

## Read a prepared timeline

Run `uv run --locked python -m studio run /path/to/manifest.json /path/to/session-library --backend dsp`.
The CLI validates the bundle and preserves its prepared audio, exact grid, section map,
timing evidence and revision in the Studio source. An audio path still uses the existing entry point.
The arrangement and source JSON paths are printed on success. Run `make check` for offline checks.

Music Copy and Recording Timeline share the legacy FLAC encoder and signal measurements.
Music Copy also accepts an installed Recording Timeline package in its runtime and preserves
the source preparation behavior for that path.

## Docker Studio

From this checkout next to `stem-analysis`, run `docker compose up --build -d` and open
<http://127.0.0.1:8765>. Set `STUDIO_PORT` to change the host port. Compose publishes on the
host loopback. Its internal server uses the same `studio` CLI as the macOS deployment.
The named `studio-data` volume holds the session library, uploads, audit log and generated
parts. Use one Studio instance per library. Stop with `docker compose stop` and resume with
`docker compose start`. Verify with `docker compose ps` and `curl -f http://127.0.0.1:8765/api/profiles`.
For a local batch arrangement, mount the same recording and stem paths as in the
audio-transcription command. The existing `rearrange.py` reads its DSP `source.json`.

```sh
docker run --rm --network none --user "$(id -u):$(id -g)" \
  --mount type=bind,src=/path/to/runs/recording,dst=/recording,readonly \
  --mount type=bind,src=/path/to/runs/stems,dst=/stems,readonly \
  --mount type=bind,src=/path/to/runs,dst=/output \
  rearrange-studio:local python rearrange.py /output/dsp-example/source.json \
  /app/profiles/six-piece.json /output/arrangement
```

Use the same mount paths in both commands because `source.json` can contain absolute paths.
The existing native session library remains available separately from the Compose volume.
The container was tested with a KICK BACK timeline and generated a score PDF and guide MIDI.
A separate Compose smoke test preserved a demo session and its rendered revision across a stop
and restart.

The host environment uses the sibling `stem-analysis` checkout through the locked editable
dependency. The Docker build installs source from the same checkout as a named build context.
Use the Music Lab revision to identify both versions.
The Docker image provides the web app, local DSP and arrangement exports. Launch macOS
workers using their documented host commands. Use the native route for paid integrations or
model workers with their own runtimes.
