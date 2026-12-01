# Optional personal guitar recordings

Public data is sufficient to start environment and model development. These recordings
would later test the user's guitar and effects. No API key or new equipment is needed.

## Initial takes

| Input | Preparation |
| --- | --- |
| Same-performance DI and wet | One 20-30 second single-note take and one 20-30 second chord/strum take, each captured as simultaneous DI and wet. |
| Playing order | List strings/frets for notes and chord names or shapes for strums. Exact hand-measured timestamps are unnecessary. |
| Settings | Record tuning, pickup, QC preset, effect order, and important settings. Screenshots are acceptable. |

Include low/high notes and repeated picking. Play familiar chords slowly, then faster.
Start with one regularly used drive preset. Separate performances recorded once for DI
and once for wet are not an aligned pair.

Add bends, slides, vibrato, and delay in a later set. Do not claim personal performance
for effects absent from the supplied recordings.

## Recording

Select Quad Cortex as the DAW audio device and connect the guitar to Input 1. Capture
mono DI and stereo wet in the same recording. Default DAW Input 1 carries DI and Inputs
3/4 carry wet; dry/wet swap can change this. Verify the signal.
[Official guide](https://neuraldsp.com/getting-started/using-quad-cortex-as-an-audio-interface).

Use 48 kHz, 24-bit WAV. QC USB audio uses 48 kHz. Export both files from the same start.
Leave about two seconds of initial silence and preserve the final tail. Monitor the
metronome through headphones. Avoid extra normalization, time stretching, or master effects.

## Location

Place files under `/Users/elsholtzia/Music/GuitarTranscriptionLab/data/user/inbox/`:

```text
inbox/
  take01_single/
    dry.wav
    wet.wav
    notes.txt
  take02_strum/
    dry.wav
    wet.wav
    notes.txt
```

Describe playing order and settings in `notes.txt`, or copy `templates/recording.json`.
Personal inputs and notes are excluded from Git and are not uploaded to external services.
Wet-only recordings can provide references, but cannot fully verify performed/effect origins.
