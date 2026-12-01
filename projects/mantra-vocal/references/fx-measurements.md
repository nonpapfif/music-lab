# Mantra 1.2.1 measurement method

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

The local canonical Mantra skill includes the original measurement tables, control mappings,
A/B timeline, and preset notes. The workspace exposes its references through
`local-data/skill-references`.
