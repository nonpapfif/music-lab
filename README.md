# Music Lab

Music Lab has two on-demand toolsets, Studio for recording and score work and Tone for presets
and measurements. They have separate environments. The main Mac checkout is `~/Projects/dev/music-lab`.
Existing jobs and sessions use their recorded source and state paths.

## Status

Status lives in a local, untracked `STATUS.md` at the checkout root.

## Code and results

| Task | Setup, commands, and results |
| --- | --- |
| Recording timelines, stem separation and layer evidence, audio transcription, band arrangements and scores, Music Copy, PDF score analysis, and improvisation practice maps | [Studio](studio/README.md) |
| MiniFreak patches and matching, Mantra preset building, vocal FX analysis and measurements, guitar effect analysis and inverse matching, Neural DSP preset editing, and native Quad Cortex planning and automation | [Tone](tone/README.md), [Quad Cortex](tone/quad_cortex/) |
| Integrated recording-to-band evidence and draft song note | [Song agent](docs/song-agent.md), `python3 tools/song_agent.py run` |
| Frozen accuracy regression checks across Studio and Tone | [Accuracy suite](docs/accuracy-suite.md), `python3 -B tools/accuracy_suite.py` |
| Confirmed guitar DI, QC and known-MIDI synth capture evaluation | [Recording kit](studio/research/README.md#new-recording-kit-evaluation), `python -m research.recording_kit` from `studio/` |

The [timeline command](studio/docs/recording-timeline.md) runs `python -m recording_timeline`
from `studio/`. Its [entry point](studio/recording_timeline/__main__.py) calls `bundle.prepare`
to publish `audio.flac` and `manifest.json`. Check the writer and the
[stem inspector](studio/docs/stem-bundles.md#inspect-a-recording-timeline) before changing the schema or audio clock.

Song notes live in `analysis/<artist>-<song>/<version>.md`. Keep audio and run artifacts outside
Git and reference them by path. Git tracks no files in `projects/`. The old component folders
listed in `.gitignore` can still hold ignored local files. For source revisions, the
pre-compaction tag, and backup paths, see [import history and recovery](docs/import-history.md).

## Open a session

Open agent sessions from the checkout root. Run `agy` there for interactive use. See
[Listen with agy](#listen-with-agy) for one-shot audio questions. Codex and `agy` read [AGENTS.md](AGENTS.md).
Claude Code and Gemini CLI import it through [`CLAUDE.md`](CLAUDE.md) and [`GEMINI.md`](GEMINI.md).
For chat clients without workspace discovery, attach the guide and the matching song note.

## Find a recording note

```sh
python3 tools/song_analysis.py kenshi-yonezu-kanden/official-mv
```

The lookup prints the [KANDEN official MV note](analysis/kenshi-yonezu-kanden/official-mv.md).

## Analyze a recording for band rehearsal

The [song agent](docs/song-agent.md) runs the local Studio and Tone commands in their
separate environments, preserves structured evidence and produces a review-pending draft.
It does not send audio to an LLM or overwrite an existing song note.

```sh
export MCOPY_ASSETS_ROOT="$HOME/Projects/dev/music-lab/studio"
python3 tools/song_agent.py run /path/to/recording.flac /path/to/new-run \
  --artist-song artist-song --version official-audio --title "Artist - Song" --kind studio
```

Resume with the same arguments and `--resume`. Read the newest `drafts/*/draft.md`
and its evidence index. Missing capabilities and unresolved values remain unconfirmed.
For live recordings, select `--kind live`; the live separation profile is required.
New live runs also select the [live timeline clock](studio/docs/recording-timeline-usage.md#live-recording-clock).
The calling agent may order the evidence using the saved synthesis prompt. It cannot add
musical values through the synthesis interface.

## Gemini audio analysis

Follow the user's audio-sharing limits for every receiving service or client, including `agy`,
chat attachments, and the Gemini API for new notes.

Check the song note and its evidence first. For a gap, send only the clip for the requested time
range with the remaining question and relevant evidence. Other chat clients may need an attachment.
Confirm the session received the clip as audio and record the method actually used in the same note.

### Listen with agy

```sh
agy -p "<prompt with absolute paths>" --model gemini-4-neon-high \
  --sandbox --output-format stream-json --print-timeout 240s < /dev/null
```

- `agy` uses the Antigravity quota. Check it with `agy -p /usage`. Run one call at a time and ask
  the user before retrying a timeout.
- Give `agy` the clip's absolute path. This sends audio to Google. Ask it to use only its file reader.
  Check the event log for `read_file` as the only tool used and confirm the path it read.
- On 2026-12-01, using agy 1.5.20 with one run per test, Neon high got a four-chord progression and
  the entry bar right. It missed tempo (120 for 96 BPM) and entry time in seconds. Stereo was uncertain.
  Neon low miscounted beeps. Carbon high timed out at 240 seconds, so its accuracy is unknown.
- Use it for suggestions about instruments, chords, and bars. Measure tempo, seconds, counts, and
  stereo locally. Let the user judge attack and tone. Credit each source as described in
  [AGENTS.md](AGENTS.md#reuse-song-evidence). Recheck after an agy or model update.

### Start a new song note

After checking past reports, you can use the separately billed Gemini API for a first full analysis
of an undocumented recording. Supply the original audio, recording version, source, and model ID.

```sh
python3 tools/song_analysis.py artist-song/official-audio --analyze-new \
  --audio /path/to/recording.flac --source 'Official audio release' \
  --model "${GEMINI_MODEL:?Set a Gemini API model ID}"
```

The tool reads `GEMINI_API_KEY` from the environment or `~/.config/secrets/GEMINI_API_KEY`.
It sends the whole supported audio file (up to 14 MB) and saves the note and a local submission receipt.
Inspect a pending receipt under the Git common directory's `song-analysis/` before re-submitting.

## Verify

Confirm the recording lookup above prints the existing KANDEN note. From the root, check
that both imports point to the shared guide and run the tool tests.

```sh
test -s AGENTS.md && test "$(cat CLAUDE.md)" = '@AGENTS.md' && \
  test "$(cat GEMINI.md)" = '@./AGENTS.md'
python3 -m unittest discover -s tools
```

From `studio/`, install the [Python development dependencies](studio/usage.md#development-and-tests)
and run `make check` for the offline tests and static checks.

The optional [local accuracy suite](docs/accuracy-suite.md) measures the frozen December 3
benchmark cohorts against their recorded baselines. These include reused test splits and
training-overlapping data; see the [December 4 claim corrections](docs/accuracy-claims-corrections.md). It uses the existing installed environments
and external SSD evidence, never downloads data or refits a model, and exits nonzero on a
regression, missing input, or failed benchmark. Run from the root:

```sh
export MCOPY_ASSETS_ROOT="$HOME/Projects/dev/music-lab/studio"
python3 -B tools/accuracy_suite.py                 # deterministic fast subset
python3 -B tools/accuracy_suite.py --full          # complete ordinary cohorts
python3 -B tools/accuracy_suite.py --area synth-duration
# Under the shared heavy-model lock, include optional specialist and synth-panel cohorts:
python3 -B tools/accuracy_suite.py --full --heavy
```
