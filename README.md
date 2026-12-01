# Music Lab

Develop the music tools and share recording-version notes in one place. Each component retains
its own environment and entry points. Installed jobs and existing sessions run from their
recorded deployments.

## Open a session

Set the working directory to `~/Music/music-lab` when opening Codex, Claude Code, or Gemini.
Codex and the local `agy` CLI use `AGENTS.md`. Claude Code follows the import in `CLAUDE.md`.
Gemini CLI follows the import in `GEMINI.md`. Edit [AGENTS.md](AGENTS.md) for shared guidance.
For chat clients without workspace discovery, attach `AGENTS.md` and the matching song record.

To open the installed `agy` CLI from this directory, run the following command.

```sh
cd ~/Music/music-lab
agy
```

Use an audio-capable Gemini session. Give it the analysis record and exact timestamp range.
For the remaining question, attach only the requested clip or verify that the session has read
it as audio. A local path identifies the source. The session still needs audio input to inspect it.
Ask for findings and the method actually used. Record them in the same Markdown file.
Opening `agy` starts a local client. Follow any user limits on sending audio to a model provider.

Use the same prompt in any client.

> For Kenshi Yonezu's KICK BACK official MV, does the 0:09.5–0:19.4 intro chant have a separate
> pitched backing line? Check the shared record first. Ask Gemini only about the missing
> evidence and add the result to the same record.

## Find a recording note

```sh
python3 tools/song_analysis.py kenshi-yonezu-kick-back/official-mv
```

Lookup reads the existing note locally. For gaps in an existing note, use the scoped Gemini
handoff above. After checking past reports, a first full analysis of an undocumented recording
can use the Gemini API. Supply the original recording, version, and model explicitly.

```sh
python3 tools/song_analysis.py artist-song/official-audio --analyze-new \
  --audio /path/to/recording.flac --source 'Official audio release' \
  --model "${GEMINI_MODEL:?Set a Gemini API model ID}"
```

The tool reads `GEMINI_API_KEY` from the environment or `~/.config/secrets/GEMINI_API_KEY`.
It sends supported audio files up to 14 MB and saves the note and a local submission receipt.
Inspect a pending receipt under the Git common directory's `song-analysis/` before re-submitting.

## Code and results

Find launch commands, verification steps, and result paths in each component's README.

| Task | Checkout |
| --- | --- |
| Recording timeline, audio transcription, playable arrangements, and Music Copy | [`studio/`](studio/README.md) |
| Stem separation and layer evidence | [`projects/stem-analysis/`](projects/stem-analysis/README.md) |
| PDF score analysis and MusicXML export | [`projects/score-analysis/`](projects/score-analysis/README.md) |
| MiniFreak patches and matching, Mantra presets and measurements, Neural DSP preset editing | [`tone/`](tone/README.md) |

The [timeline setup](studio/docs/recording-timeline.md) shows how to run
`python -m recording_timeline` from `studio/`. Its [entry point](studio/recording_timeline/__main__.py)
calls `bundle.prepare` to publish `audio.flac` and `manifest.json`. Trace the manifest into
[`stem-analysis`](projects/stem-analysis/README.md#inspect-a-recording-timeline) when changing
the audio clock or schema.

Shared results go in `analysis/<artist>-<song>/<version>.md`. Reference audio and run artifacts by path.
See the [KICK BACK official MV record](analysis/kenshi-yonezu-kick-back/official-mv.md).
See [source history and local recovery](docs/import-history.md) for upstream revisions and snapshots.
The Git tag `archive/music-lab/pre-compaction-20261201` preserves the source before the removals.
Archived research results and benchmark evidence are under
`~/Music/repository-backups/research-results-20261201` on the original Mac.

## Verify

From this directory, check the three client entry files and the shared document.

```sh
test -s AGENTS.md && test "$(cat CLAUDE.md)" = '@AGENTS.md' && \
  test "$(cat GEMINI.md)" = '@./AGENTS.md'
python3 tools/song_analysis.py kenshi-yonezu-kick-back/official-mv
```

Both imports point to the shared file. The lookup prints the existing KICK BACK record.

From `studio/`, install the [Python and npm development dependencies](studio/usage.md#development-and-tests)
and run `make check` for the offline tests and static checks. Run `make browser-check` from the
same directory with a compatible browser installed to exercise the Studio demo, editing and
score downloads.
