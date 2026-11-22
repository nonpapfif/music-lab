# recording-timeline

## Role

Identify the reference recording and define its musical timeline.

## Input

A reference recording or source link, the selected version, and an optional trim range.

## Output

Recording identity and hash, source offsets, and a versioned map of beats, measures, and sections.

The command publishes a new directory containing `audio.flac` and `manifest.json`.
The input is never edited. See [usage and the file contract](usage.md).
