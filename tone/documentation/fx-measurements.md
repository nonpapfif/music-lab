# Mantra 1.2.1 measurement method

The historical measurements used Python 3.12.15, NumPy 2.5.5, and SciPy 1.18.1.
See the [measurement commands](../README.md#mantra-measurements) for the current environment.

Run the FX sweep to generate `fx-sweep.csv`. The offline AU host uses 48 kHz mono input,
512-frame blocks, and stereo output. It uses a short calibration pulse followed by four synthetic
vowel notes. The full matrix includes MIDI Hold and post-vocal decay. Use `display_value` to
match an AU setting with its plugin control label.

`rms_db` measures the two-channel vocal window. `side_db` measures the RMS of (L − R) / 2.
`tail_db` describes the 4–6 second tail. Level units are dBFS and −160 is the analysis floor.
`first_echo_ms` and `repeat_peak_ms` use the 20–1450 ms window after the calibration pulse.
Interpret them with the effect type, since modulation and host latency can also produce peaks.

Run the modulation rate sweep to create `fx-rates.csv` for Chorus, Flanger, and Phaser.
The strongest measured amplitude cycle can be a multiple of the displayed free-running rate.

The installed Mantra skill's `references/` directory includes the original measurement tables,
control mappings, A/B timeline, and preset notes.
