# Project instructions

Apply $project-standards before changes. Use the [verification commands](README.md#verify)
for preset tools, codec changes, and matcher edits.

- Preserve the MiniFreak renderer source hashes used by the cache. Use an aligned reference
  and performance MIDI plus a fresh output directory for a real render check.
- Preserve binary preset round-trips and the Neural DSP codec interface used by Mantra.
  For Mantra preset changes, also run the [read-back example](README.md#mantra-presets).
- Preserve measured Mantra FX results. For FX host changes, run the
  [one-group AU probe](README.md#mantra-measurements) in a new temporary directory.
- Keep generated presets, audio, audits, library exports, and measurements outside tracked paths.
