# Prospective synth default panel

Compare the current Studio Basic Pitch synth decoder with the Tsumugi keyboard
specialist on newly generated synthesizer performances. The panel is test-only:
no model, threshold, selection rule or note label is fitted to its predictions.

All prospective gates passed. Macro onset / onset+offset F1 was 0.618/0.270
versus 0.772/0.570 for 80 clean clips and 0.350/0.133 versus 0.452/0.299 for
40 separated clips (Basic Pitch versus Tsumugi). Overall paired onset and offset
intervals were positive for both conditions. MiniFreak-only offset intervals and
several class-specific intervals still include zero. Individual patches can
regress: the clean Surge bass variant 1 lost 0.476 onset and 0.420 onset+offset
F1 on average across its two performances. New model-assisted Studio
sessions automatically select Tsumugi for recognized synth stems with installed
assets. Use `--no-tsumugi-synth` to select Basic Pitch; the two explicit pitch
decoder options also retain Basic Pitch. The explicit standalone Basic Pitch
command and ordinary keys/bass/guitar routes keep their existing decoder.

## Data and versions

The external experiment directory is
`/Volumes/external/music/experiments/accuracy-20261203/synth-panel`.
It contains the prospective decision rule (`FROZEN.md`), renderer asset paths and
hashes (`assets.json`), exact MIDI and rendered audio, plugin state/readbacks,
the frozen manifest, separated-stem receipts and per-clip predictions.
The complete score and decision are in `results.json` and `REPORT.md`.

There are 40 patch clusters: two patches for each of lead, pad, pluck, synth bass
and synth keys on each of the following engines.

| Engine | Version / license | Patches |
| --- | --- | --- |
| Surge XT | 1.3.4, GPL-3.0-or-later | Programmed oscillator shapes, filter and ADSR variants |
| Dexed | 1.1.1, GPL-3.0 | Programmed FM algorithms, operator ratios and envelopes |
| TimGM6mb / TinySoundFont | Debian bank 1.3-5 (GPL-2), TinySoundFont 0.9 (MIT) | GM programs 80/81, 89/91, 107/108, 38/39 and 4/5 |
| MiniFreak V | 5.1.2.6282, proprietary local installation | Two named factory patches per class |

The local free engines and SoundFont were previously obtained from their
published distributions; versions, URLs, licence texts and executable hashes are
recorded in the report. MiniFreak runs as the installed software plugin offline.
The new sequences are generated from unique deterministic seeds, with variable
tempo, pitch, polyphony, note duration and velocity. They do not use Lakh or
Slakh compositions. Patch and rendering-domain overlap with training remain
possible. Each 12-second clean clip uses MIDI key-on and key-off labels.

The first of two performances per patch is also tested with a new artificial
guitar/bass/percussion backing at 0 dB target-to-backing RMS. The 40 mixtures are
concatenated with two-second silence guards (560 seconds), then processed through
the default live-video ensemble's unchanged Mega-53 synth route. The ordinary
SW Fixed studio-song route does not isolate synth. The prepared clock and
delivered synth FLAC are checked before extracting each 12-second window at its
original sample offset.

## Reproduce

Run from `studio/` using the existing installed runtimes. Keep all output and
temporary files under an external experiment directory. For a fresh reproduction,
create a new directory with a copy of `assets.json` (absolute local plugin,
factory preset, SoundFont and TinySoundFont renderer paths), adjust paths if
needed, copy `FROZEN.md`, and create the log and temporary directories there.
For Surge, use an experiment-local copy of its resources and isolated home
directory via `SURGE_DATA_HOME` and `CFFIXED_USER_HOME`.

```sh
export MCOPY_ASSETS_ROOT="$HOME/Projects/music/music-lab/studio"
export E=/path/to/new-external-panel
export TMPDIR="$E/tmp" PYTHONDONTWRITEBYTECODE=1
T="$HOME/Projects/music/music-lab/tone/.venv/bin/python"
A="$MCOPY_ASSETS_ROOT/.venv/bin/python"
for engine in surge dexed timgm minifreak; do
  "$T" research/transcription_gt/synth_panel_data.py "$E" "$engine"
done
"$A" -m research.transcription_gt.synth_panel "$E" freeze
# Separate and run Tsumugi only under the shared sep.queue / sep.lock window.
"$A" -m research.transcription_gt.synth_panel "$E" separate
"$MCOPY_ASSETS_ROOT/environments/musiccopy/bin/python" \
  -m research.transcription_gt.synth_panel "$E" tsumugi
"$A" -m research.transcription_gt.synth_panel "$E" basic
# Include mir_eval 0.8.2 on PYTHONPATH.
"$A" -m research.transcription_gt.synth_panel "$E" evaluate
```

The Tsumugi stage calls the normal Music Copy worker with its original keyboard
checkpoint and allowed instrument IDs, caching the unchanged model/settings
only. Basic Pitch uses `predict(..., family="synth")` including the default
release refinement. Neither method receives the reference notes. Both models
see exactly the same waveform per condition. New output files are required for
the final evaluation.

## Decision rule

One-to-one mir_eval matching uses 50 ms inclusive onset tolerance, 50 cents pitch
tolerance and, for onset+offset F1, max(50 ms, 20% of reference duration). Macro
F1, sample SD, pooled precision/recall and all note matches are saved per condition
and class. The paired 95% percentile intervals resample whole patch clusters
within each engine/class stratum (20,000 replicates, seed 20261204).

Adopt Tsumugi only if the four overall intervals (clean/separated, onset/offset)
all exclude zero on the positive side, and every class/condition/metric mean
difference is at least -0.03 with interval lower bound greater than -0.10.
All 120 planned clips must be present. The synth keys and synth bass classes are
tested as synth stems; the rule does not change ordinary piano/organ or bass
defaults. The raw MIDI-gate metrics do not measure audible envelope tails,
final band arrangement, guide playability or human-performed recordings.

Run `make check` to verify the evaluation harness, including unique performance
generation, patch-cluster resampling and the prospective gate.
