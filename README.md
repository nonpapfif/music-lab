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

## Read a prepared timeline

Run `uv run --locked python -m studio run /path/to/manifest.json /path/to/session-library --backend dsp`.
The CLI validates the bundle and preserves its prepared audio, exact grid, section map,
timing evidence and revision in the Studio source. An audio path still uses the existing entry point.
The arrangement and source JSON paths are printed on success. Run `make check` for offline checks.

To use the shared legacy source renderer, install the local recording-timeline checkout into
the Music Copy runtime. A compatibility implementation remains available in standalone checkouts.

## Generate a rehearsal tone set

Run `./tone_set/generate.command 'KICK BACK' --out /path/to/new-set` on the Mac.
`tone_set/generate.py` calls the sibling `quad-cortex-tone`, `mantra-vocal`, and
`minifreak-lab` projects and writes the cue sheet, evidence, and preset bank.
`tone_set/run-python tone_set/studio.py --help` lists independent device requests.
Use `TONEDESK_PYTHON` to select the macOS plugin runtime. Set `TONEDESK_PROFILE_DIR` to the
local directory containing `tone-phrases.json` and the paired JSON and Markdown song profiles
under `songs/`. Compare `effects.json` with the existing guide and inspect the generated presets.
The optional tone-description model is a local offline runtime.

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

The Docker development build uses the sibling `stem-analysis` working tree as a named context.
Host `uv sync --locked` still uses the private Git revision recorded in the Studio lock.
The Docker build exports the remaining dependencies from the lock and installs the local
stem-analysis source in their place. Capture `git -C ../stem-analysis rev-parse HEAD` and
`git -C ../stem-analysis diff` with a build report when reproducing an image from uncommitted
development changes. No GitHub credentials enter the image. The Docker image provides the
web app, local DSP and arrangement exports; launch the plugin-dependent ToneDesk CLI and macOS
workers using their documented host commands. Use the native route for paid integrations or
model workers with their own runtimes.


## Local learning and monitoring

Check assignment alternatives for required parts and physical playability. Record player decisions during an at-tempo rehearsal.
Studio reports HTTP availability. The [music dashboard](http://127.0.0.1:3000/d/music-projects) shows the observation scope.
See the [local evaluation plan](</Users/elsholtzia/Projects/Project Index/Projects/music-local-learning.md>) for the acceptance criteria.
