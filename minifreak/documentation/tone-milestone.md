# Finite tone calibration protocol

The first milestone covers editable bass, lead, pluck, and pad drafts from short Korean or English
requests. The acceptance inputs are frozen in `minifreak_lab/data/tone-protocol.json`.

## Fixed design

The calibration has 192 cases from four baseline recipes, eight states, two pitches, and three
independent plugin loads. Each family has a dry baseline, low and high Cutoff, low and high
Attack, low and high Release, and one Reverb Enable change. The reverb type and settings are
fixed across the dry and wet comparison. Every intervention changes one parameter.

Bass uses MIDI notes 36 and 48. Other families use 60 and 72. Each clip is 12 seconds at
48 kHz, with a 512-sample buffer and playback gain 0.25. The note starts at 0.5 seconds and
ends at 2.5 seconds with velocity 90. The seed controls case order. Plugin randomness may vary.

## Evidence

- Brightness uses the median spectral centroid in the configured note-on window, with channel
  power combined before the statistic.
- Attack uses the first 10–90% RMS envelope rise and records onset latency.
- Release uses the time to a 20 dB drop from the note-off reference. A note that has already
  decayed can be unmeasurable. A tail beyond the clip is right-censored.
- The reverb comparison uses post-note-off energy and decay evidence.

Keep silence, nonfinite output, preview clipping, plugin errors, timeouts, and evidenced
external-input requirements in the denominator. A supported direction needs three valid
repeats per condition and separated ranges in the same direction at both pitches. The
comparison is descriptive.

## Completion

Require all named checks, 192 case records, and a generated result for each of the four fixed
prompts. Measure every requested attribute on new renders of each combined final patch at both
pitches. Retain editable JSON and dependencies, `.mnfx`, `.vstpreset`, WAV, hashes, and the
selection evidence. Load the exported archive's internal preset in a fresh plugin to verify
the patch name and changed settings.

The independent Astra review must approve the exact source and evidence hashes. A scoped fix
starts with preserved failure evidence and a new frozen run after validation. Listening approval
and hardware transfer are separate milestones.

The delivery checks also require a measured support table with a runnable command, portable
reconstruction from a copied output folder, and one fixed two-attribute generation attempt.
That attempt must preserve its outcome even when the combined conditions are unsupported.
The user authorized local Git history for code, tests, recipes, and documentation. Raw presets,
generated audio, and run evidence remain local and excluded from Git.
