# Music Lab

Shared development instructions and recording-version notes for the music projects. This local
workspace is ready for agent sessions. Existing project code and execution live in their own
checkouts.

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

## Code and results

Current development checkouts live under [`~/Music/projects`](../projects/). Find the launch,
verification, and result paths in the owning checkout's README.

| Task | Checkout |
| --- | --- |
| Recording version and timeline, stems, audio transcription | `recording-timeline`, `stem-analysis`, `audio-transcription` |
| PDF or MusicXML, playable arrangement, rehearsal comparison | `score-analysis`, `rearrange`, `rehearsal-review` |
| Quad Cortex or Neural DSP guitar, MiniFreak, Mantra vocal | `quad-cortex-tone`, `minifreak-lab`, `mantra-vocal` |

In `recording-timeline`, `python -m recording_timeline` enters `recording_timeline/__main__.py`
and calls `bundle.prepare`. It publishes `audio.flac` and `manifest.json`. Trace the manifest into
`stem-analysis` when changing the audio clock or schema.

Shared results go in `analysis/<artist>-<song>/<version>.md`. Reference audio and run artifacts by path.
See the [KICK BACK official MV record](analysis/kenshi-yonezu-kick-back/official-mv.md).

## Verify

From this directory, check the three client entry files and the shared document.

```sh
test -s AGENTS.md && test "$(cat CLAUDE.md)" = '@AGENTS.md' && \
  test "$(cat GEMINI.md)" = '@./AGENTS.md'
```

The command exits successfully when both imports point to the shared file.
