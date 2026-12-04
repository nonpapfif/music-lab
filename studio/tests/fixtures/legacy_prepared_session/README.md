# Legacy prepared-grid upgrade fixture

`session.json` and `source.json` are unedited text receipts from the actual
`StudioService.import_audio` at commit `3406099` before this branch's grid fix.
The synthetic two-second input used little-endian signed PCM16, 44,100 Hz mono,
with sample `(i % 200 - 100) * 40` for `i = 0..88199`. The standard-library WAV
writer regenerates the exact original file in the regression test.

The old API call omitted `steps_per_beat` and supplied a prepared 120 BPM,
four-step timeline. It saved 2 in the session field but used 4 in the source.
The test restores the original receipts and input in disposable storage and
exercises the current service without editing the old metadata. No audio,
model or other run artifacts are tracked here.
