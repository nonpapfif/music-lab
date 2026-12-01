# Rearrange

A local rehearsal studio for turning a reference recording into an editable band arrangement.
Import a mix or a mix with aligned stems, review the evidence against the recording, then try
several lineups. Each version retains its full score, separate performer charts, practice audio,
MIDI, rehearsal cues and phrase-by-phrase decisions.

## Start the studio

Use Python 3.11 or 3.12, uv, and FFmpeg on your PATH for compressed formats.
Studio includes the [stem bundle and separation commands](docs/stem-bundles.md).

If you have an old MusicCopyLab `.venv`, select a separate environment for Studio
before the first `uv sync` or `uv run`. Set these variables from `studio/`:

```sh
export UV_PROJECT_ENVIRONMENT="$PWD/environments/studio"
export MCOPY_PYTHON="/absolute/path/to/old/music-copy/.venv/bin/python"
```

From `studio/`:

```sh
uv sync --locked --python 3.12 --no-dev --extra separation
uv run --locked --no-dev --extra separation python -m acoustic.setup_model
uv run --locked --no-dev --extra separation python -m studio serve
```

Open <http://127.0.0.1:8765>. The bundled browser interface needs no build step. The server
listens on loopback. Use one server process per library. Set `--data /path/to/library` or
`--port 8766` if needed. Default sessions live in `runs/`. No cloud service or API key is used.

The optional `separation` extra installs CPU Demucs, Torch, Torchaudio and ONNX Runtime. The
optional `demucs` extra provides the same pinned Demucs runtime for stem bundle extraction.
The setup command downloads and verifies the Basic Pitch checkpoint. Demucs may download its
checkpoint the first time a selected model runs. Default model storage is `models/`.
To use only the bundled demo, supplied stems or spectral estimates:

```sh
uv sync --locked --python 3.12 --no-dev
uv run --locked --no-dev python -m studio serve
```

## Arrange and rehearse

1. Open **Demo session** for the original eight-bar *Window Steps*, or select **Choose recording**.
   The demo uses hand-entered notes and a locally synthesized reference. Uploaded audio is
   analyzed. Add optional aligned stems with unique names such as `bass`, `vocals` or `guitar`.
2. Choose a backend in **Analysis settings & stems**. Auto prefers supplied stems, then installed
   Demucs, then a spectral mix estimate. A cached six-source checkpoint enables guitar and piano
   estimates. Choose **Demucs (six stems)** to request it explicitly. DSP on a mix estimates
   a dominant line. WAV/AIFF/FLAC use libsndfile; common compressed inputs also use FFmpeg.
   The web upload limit is 256 MiB including multipart overhead, with at most eight stems.
3. Review sections, track levels and uncertain phrases under **Source review**. Audition the
   original bar or choose any available stem in **Listening desk**. Source review shows when
   simpler DSP analysis was used because the Basic Pitch checkpoint or runtime was missing.
   Enter one grid step per space. Choose one, two or four steps per beat when analyzing
   (two by default). Download each track’s raw/model or quantized source MIDI under
   **Source transcription MIDI**. Enter MIDI pitches joined with `+` for a chord, `-` for rest or
   `?` for a missing phrase.
   Changed steps retain their original notes and analysis provenance. Set a first downbeat in
   source seconds, tempo or meter before importing, or reanalyze the current recording with
   corrected settings. This starts a new analysis revision and keeps prior arrangements.
4. Choose a lineup, edit the players and their supported roles, or save a custom browser preset.
   Profiles support 1–16 performers, skill 1–5, MIDI range 12–127, simultaneous note limits and
   instrument switches with available rest bars. Opt in to simultaneous backing vocals and enter
   that performer's vocal range and skill. See `profiles/` for examples. Browser drafts
   persist on this browser origin. The service retains submitted profiles and source revisions.
5. Generate an arrangement. Open full or individual PDFs to print, import MusicXML into notation
   software or practice with the synthesized guide. Guitar and bass charts also include TAB.
   Each player also gets a FLAC solo guide and a minus-one mix.
   Read the arrangement decisions and effect cues. Select another lineup and generate again
   from the same evidence without running separation or transcription again.

The demo provides a known example. Audio-derived notes, downbeats, instrumentation, chord/key
labels and effect candidates need listening review. Relative energy is a level measurement and
can include bleed. Model source labels can group several instruments. Confident allocation to a
performer does not confirm how parts were played on the recording.
[Audio methods, model provenance and limitations](docs/audio.md).

## Command line

```sh
uv run --locked --extra separation python -m studio run reference.wav runs --profile six-piece
uv run --locked python -m studio run reference.flac runs --backend dsp --bpm 104 \
  --meter 4 --steps-per-beat 2 --first-downbeat 0.24 --stem bass=bass.flac --profile profiles/five-piece.json
uv run --locked python -m studio serve --data runs
```

The command prints the session ID, revised source and arrangement directory. A failed run exits
nonzero. Existing sessions remain in the library. Pass a prepared
[timeline manifest](docs/recording-timeline.md) as the input to keep its aligned audio, exact grid,
section map, timing evidence, and revision. To arrange a hand-authored passage or a
[`source.json` from DSP transcription](docs/audio-transcription.md#results) directly:

```sh
uv run --locked python rearrange.py examples/passage.json examples/two-guitars.json out/example
```

Direct CLI failures append a record to `audit.jsonl` in the parent of the requested output
directory (for example, `out/audit.jsonl`). The error includes the job ID for that attempt.

The dry mix is `guide.wav`. When a measured cue matches a declared performer effect,
`guide-effects.wav` auditions the same arrangement and timing with that live approximation.
The cue sheet identifies the device, measurement and bypass point. Personal FLACs stay dry.

## Music Copy workflows

Use the Studio CLI to prepare or resume a recording and run a local-first stem plan.
Music Copy uses its own Python environment and checkpoints. Its default run
directory is `runs/music-copy/` under this checkout.

```sh
uv run --locked python -m studio copy run "Artist - Song" \
  --input /path/to/reference.flac --run-root /path/to/copy-runs
uv run --locked python -m studio copy status RUN_ID --run-root /path/to/copy-runs
uv run --locked python -m studio separation check --plan /path/to/separation.json
```

Studio can import the prepared `source/input.flac` and aligned FLAC stems from the same run.
Select them in the browser's recording and stems fields or pass each stem as `--stem NAME=PATH`
to `studio run`. The user-supplied stem labels and hashes are recorded in Studio's analysis
evidence. See [Music Copy setup and commands](docs/music-copy.md).

## Components and handoffs

| Component | Responsibility and output |
| --- | --- |
| `rearrange_studio/cli.py`, `rearrange_studio/server.py` | CLI and loopback HTTP presenters. Parse files/forms and send typed commands to the shared service. HTTP exposes only registered local media and artifacts, with byte ranges for audio. |
| `rearrange_studio.service.StudioService` | Application facade. Receives a `Recording` and `AnalysisOptions` or a revision-bound `ArrangementRequest`. Returns a job with a session ID and completion future. |
| `rearrange_studio.store.RunRepository` | File repository. Allocates opaque session IDs, publishes a manifest via atomic replacement and resolves registered artifact names. Each analysis or variant uses a separate folder. |
| `rearrange_studio.store.JobExecutor` | Bounded worker pool. Two running jobs and four total admitted jobs. Prevents parallel updates to one session and rejects stale revisions. Interrupted imports can be retried. |
| `rearrange_studio.audit.AuditLog` | Append-only JSONL audit per library, including timestamps, session/correlation IDs, phase, revision, backend and sanitized errors and causes. See `audit.jsonl` or the failed session's audit link. |
| `rearrange_studio/workflow.py`, `rearrange_studio/demo.py` | Analyze or synthesize reference evidence. Apply scoped edits to a new revision and hand the result and lineup to the renderer. Original analysis and older variants retain their artifacts. |
| `acoustic/` | Analysis facade and pluggable separation/transcription strategies. Return timed bar/phrase evidence, model outputs and media provenance. |
| `arrangement/`, `arrangement/score/` | Validate source and profile, plan playable performer assignments and export concert-pitch scores, TAB, PDF, MIDI, synthesized practice WAV and effect cues. |
| `musiccopy/` | Music Copy pipeline, separation, transcription, and engraving. Each workflow emits its own run records and artifacts. |
| `score_pdf.py`, `homr_offline.py` | [PDF score analysis](docs/score-analysis.md) uses the optional `pdf` extra for previews, source-linked crops, and MusicXML/MIDI analysis. OMR uses a separate homr interpreter and keeps raw XML with its crop and log. |
| `web/`, `frontend/` | Browser modules, HTML and CSS are served directly from `web/`. The type declarations live in `frontend/`. The browser edits performers and phrases, auditions media and reads versioned results. |

## Development and tests

Install Node.js 22 or later and npm to change the frontend. Run from `studio/`:

```sh
uv sync --locked --python 3.12
npm ci
make check
```

This runs Ruff lint/format, mypy, pytest, Biome, strict TypeScript checks and Node tests,
including the timeline, stem analysis, DSP transcription, Music Copy, and PDF score tests.
Run `uv run --locked pytest -q checks/test_stem_transcription.py` to check the DSP command alone.
The [audio checks](docs/audio.md#reproducible-quality-check) describe model and dataset exercises.
Edit the browser modules in `web/` and run
`npm run build` to type-check them. Studio serves these files directly and needs only the
Python runtime. To run the real browser scenario, install Playwright Chromium or choose an
installed Google Chrome:

```sh
uv run --locked playwright install chromium
make browser-check
# For an existing Chrome installation
make browser-check BROWSER_ARGS='--channel chrome'
make browser-check BROWSER_ARGS='--executable-path "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser"'
```

The browser check starts a temporary local service, edits a phrase, reloads the draft, renders two
lineups, downloads a PDF and checks the mobile layout. It uploads a second source, checks playback
from the start and from a later bar, and reruns analysis with a corrected downbeat. Chromium uses
a fake audio output stream for the check, so playback still advances without a working speaker
or audio device. The check verifies decoding, seeking and stopping in the real media player.
Model checkpoints, libraries, outputs and environment files are excluded from version control.
