# Separation accuracy experiments

These utilities do not change the production separation configuration. Run them from
`studio/` with the existing MSST interpreter and model assets. Put the evaluation
environment, prepared audio, model outputs, metrics, and temporary files on external storage.

```sh
export MCOPY_ASSETS_ROOT="$HOME/Music/music-lab/studio"
export EXP=/Volumes/external/music/experiments/accuracy-20261203/separation-sdr
UV_CACHE_DIR="$EXP/cache/uv" uv venv --python 3.12 "$EXP/eval-venv"
UV_CACHE_DIR="$EXP/cache/uv" uv pip install --python "$EXP/eval-venv/bin/python" \
  museval==0.4.1 numpy soundfile scipy pyyaml
export TMPDIR="$EXP/tmp" XDG_CACHE_HOME="$EXP/cache" PYTHONDONTWRITEBYTECODE=1
```

Input is a directory of song directories. Each must contain an aligned, 44.1 kHz
`mixture.wav` and labelled reference WAVs:

| Dataset mode | Reference stems |
| --- | --- |
| `musdb` | vocals, drums, bass, other (MUSDB18-HQ classes) |
| `slakh` | drums, bass, guitar, piano, other; mono evaluation |
| `multitrack` | vocals, drums, bass, guitar, piano, other; stereo evaluation |

The last two modes can include independent, possibly overlapping `keys.wav` and
`synth.wav` references. Use all-zero WAVs for absent additive classes. Do not substitute
another model's estimate for a labelled reference.

```sh
"$EXP/eval-venv/bin/python" -m research.live_separation_conditions \
  --dataset slakh --data "$EXP/datasets/slakh-priority-excerpts" \
  --output "$EXP/datasets/live-slakh" --condition clean --condition live \
  --track Track01960 --seconds 30
"$EXP/eval-venv/bin/python" -m research.separation_benchmark \
  --dataset slakh --data "$EXP/datasets/live-slakh/live" \
  --output "$EXP/runs/slakh-live/live" --track Track01960 --priority --sdr-only
```

Each live-condition receipt records source hashes, sample interval, condition and output
hashes. All in-mix source contributions undergo the same room/spill/crossfeed and
compression gain where applicable. Synthetic crowd noise is separate from the instrument
references. Lossy codecs change the mixture only; their residual counts as distortion.
The individually isolated conditions are room, crowd, bleed, compression, mono, AAC and
Opus. The composite conditions `live` and `live-opus` combine the first five with
AAC and Opus, respectively. These are controlled
proxies, not measurements of a specific venue.

The separator calls the production Music Copy single-job entry point for SW Fixed and
the configured isolated MSST worker for Mega 53 and Viper. Viper predicts vocals only, so
its MUSDB comparison keeps SW for the other classes. ListrA accepts an isolated guitar
estimate; use `--listra` for a smoke test, not a lead/rhythm accuracy claim without
role-labelled references. `--priority` adds independent guitar, piano, keys and synth
scores plus fixed equal-weight/component comparisons.

Per-track metrics contain one-second BSS Eval v4 image SDR frames, median over valid
frames and zero-mean, single-scale SI-SDR over the complete excerpt.
`--sdr-only` uses the same museval framing, silent-frame policy and image SDR ratio,
without calculating the distortion filters needed for ISR/SIR/SAR. The latter cancel
from the SDR calculation. Validate numerical equivalence against a complete museval
run when changing versions. Use a separate evaluation run directory for different
inputs or model settings.

For real recordings with no reference, use `research.real_live_check` to compare two
overlapping windows. Model agreement and cross-stem correlation are diagnostic proxies,
not source separation SDR or proof of bleed removal.
Use `research.live_preprocessing` to compare fixed spectral subtraction, increased
overlap, or SW vocal subtraction against the same input's SW default; it writes
experimental copies of configurations and never edits the installed model.
Use `research.summarize_separation --runs ... --clean ... --priority --output ...`
for per-track scores, paired deltas, medians, means and population standard deviations.
`research.active_reference_diagnostics` adds a separate priority-score diagnostic for
reference-frame RMS >= -100 dBFS. This avoids interpreting floating-point convolution
tails in otherwise silent frames as instrument activity. It retains the unmodified
standard SDR rather than replacing it.
`research.score_profile_bundle` scores a published live-profile bundle against labelled
references and its retained component renders, accounting for source preparation gain.

## Frozen live-video guitar and keyboard comparison

`research.fetch_slakh_live` downloads a pinned mirror of Slakh2100 redux (CC BY 4.0).
It freezes eight official validation tracks and 24 different official test tracks with
active paired guitar/keyboard labels. It checks the full source sum against the
original mix and takes the first qualifying 15-second window, without using model
outputs for selection. Each split is balanced by synth presence and AAC/Opus.

```sh
"$EXP/eval-venv/bin/python" -m research.fetch_slakh_live --output "$EXP/round2"
"$EXP/eval-venv/bin/python" -m research.live_round2 prepare --root "$EXP/round2"
# Only run while holding the shared model inference lock.
"$EXP/eval-venv/bin/python" -m research.live_round2 run --root "$EXP/round2" --minutes 50
```

Before the run, put the pinned anvuew BS Roformer dereverb
[`config.yaml` and checkpoint](https://huggingface.co/anvuew/dereverb_bs_roformer/tree/bd5c6b55a429b4b74ce85fe5dcb690cfe36d91ec)
in `round2/models`. The model is for the experiment only and its checkpoint SHA-256
is checked. The run compares fixed SW and Mega routes, Mega subtype sums, weighted
blends, pre/post dereverb chains and SW overlap 4. It freezes candidate choices on
validation before opening test scores, saves paired track-level deltas, exact sign
tests and deterministic 10,000-resample bootstrap intervals, and repeats the accepted
routes on KBS and the verified official live recording. The latter requires the
original documented video and its 44.1 kHz stereo FLAC in `round2/real-official`.
The KBS recheck reuses the verified Round 1 component renders. No ground truth exists
for either live recording.

If the cleanup candidate fails and the blend family warrants confirmation, acquire
a fresh, disjoint official test sample with `--prior-manifest`. The confirmation
candidate is selected only from the original validation results (weighted blends,
positive paired SI-SDR, active SDR margin 0.1 dB), not from the first test's scores:

```sh
"$EXP/eval-venv/bin/python" -m research.fetch_slakh_live \
  --output "$EXP/round2b" --prior-manifest "$EXP/round2/frozen-dataset.json"
"$EXP/eval-venv/bin/python" -m research.live_round2 prepare-confirmation \
  --root "$EXP/round2b" --prior-tuning-policy "$EXP/round2/selected-policy.json"
# Only under the shared model inference lock.
"$EXP/eval-venv/bin/python" -m research.live_round2 run-confirmation \
  --root "$EXP/round2b" --prior-tuning-policy "$EXP/round2/selected-policy.json"
```

For a larger independent final replication, use `--test-items 32` and a second
`--prior-manifest` to exclude the first confirmation as well. Pass that second
manifest to both confirmation commands via `--previous-confirmation-manifest`.
Every cohort has its own frozen input/selection receipts. Report failed gates
as well as positive metrics; do not select a weight from held-out scores.

Run `make check` for offline tests. Check `metrics-*.json` and
`priority-metrics-*.json` for the measured scores, and the worker jobs and logs for
input/model identity. No listening or instrument-role verification is implied.

**Correction (2026-12-04; [#59](../../docs/accuracy-claims-corrections.md#pr-59)).** The 24 primary
synthetic Slakh live-like tracks show +0.59 dB chunk-median SDR (simplified per-second SNR, silent
chunks skipped), median SI-SDR +1.56 dB. The +6.61 dB mean SI-SDR is dominated by nine near-silent
default estimates. The remaining 15 yield +0.38/+0.68 dB. No real concert reference or checkpoint
training independence was established.

## Dense known-answer band-context attribution

`research.dense_mix` builds additive studio and paired real/synthetic audience mixtures from
aligned 44.1 kHz source files. The two live-like conditions use the same deterministic synthetic
hall and 12 dB music-to-noise ratio; a real audience clip does not make the room simulation a real
concert. The manifest keeps the full source paths, note labels and generated waveform hashes.

Prepare a new external result directory with a JSON spec containing `conditions` (any of
`studio`, `live-real`, `live-synthetic`) and `items`. Each item contains a unique `id`, a
`sources` mapping (aligned guitar, keys, synth, bass, drums and vocals audio),
optional `aligned_sha256` hashes, an aligned `audience` path, and a `notes` mapping
with guitar/keys/synth lists of pitch, start and end in local seconds. Add string/fret to
guitar labels. Preserve the original performance labels and supplied audio independently.

```sh
export MCOPY_ASSETS_ROOT="$HOME/Music/music-lab/studio"
P="$MCOPY_ASSETS_ROOT/.venv/bin/python"
"$P" -m research.dense_mix prepare /path/to/spec.json /path/to/new-mixes
# Prepare a recording-timeline bundle and run native separation under the shared lock.
# Use studio run with --stem-bundle (or explicit oracle --stem inputs) and --profile band-live.
"$P" -m research.dense_mix score /path/to/new-mixes/manifest.json item-studio \
  /path/to/actual/arrangement /path/to/metrics.json
```

The score command reads the actual Studio review, guide MIDI, full MusicXML and published TAB,
using the saved playback clock and source-instrument assignment identities. Add `--individual`
only when the two keyboard sources are separate in the run. Report the joint keyboard reference
for a grouped estimate; do not attribute grouped notes to an individual piano or synth.
Scores include raw 50 ms exact-pitch onset, raw offset, grid, phrase, arrangement, published
score and guitar TAB (both pitch/onset and exact string/fret). Native guitar assignment is
separate from guitar-origin notes assigned to another performer. Unresolved shared-staff
attributions are retained in the ambiguous ledger, not credited twice.

Use the same-condition oracle stem run to bound transcription loss independently of the
separator, and an explicit-stem replay of the same delivered SW files to isolate the verified
SW guitar decoder route. These are controlled mixture-recovery metrics, not evidence of
commercial-song note accuracy. Reproduce the model-free checks with `make check`.

## Dense keyboard separation route confirmation

`research.keys_route` compares the normal SW piano delivery against the existing
individual piano/synth live-video ensemble on the same frozen dense mixtures.
It checks the actual Studio model and stem receipts and measures delivered
keyboard waveform SDR and raw note F1 against joint keyboard truth. Candidate
piano and synth predictions are concatenated without duplicate removal; their
delivered waveforms are summed without fitting a gain. Its primary gate requires
positive lower bounds for both 95% paired context-bootstrap intervals and exact
SW guitar, bass, vocal and drum model/audio/note-event parity. The three
conditions for each source context are resampled together, not as independent songs.
It also reports individual keyboard targets, offset F1 and score F1 as diagnostics.

See `/Volumes/external/music/experiments/accuracy-20261203/keys-route/` for
the frozen source spec, driver scripts, separation and Studio logs, match receipts
and REPORT.md. Prepare a new external run with the same six-layer mixture
constructor above (keyboard labels are sufficient for this specific scorer).
Use the existing Python environment and set `MCOPY_ASSETS_ROOT` as above.
For each prepared audio bundle, run the following two extraction routes only
under the shared model queue/lock:

```sh
"$P" -m stem_analysis separate RECORDING_MANIFEST SW_BUNDLE \
  --model bs-roformer-sw-fixed-installed --targets guitar piano vocals bass drums
"$P" -m stem_analysis separate RECORDING_MANIFEST INDIVIDUAL_BUNDLE \
  --model live-video-ensemble --targets guitar piano synth vocals bass drums
"$P" -m studio run RECORDING_MANIFEST RUN_LIBRARY --profile band-live \
  --backend auto --stem-bundle STEM_BUNDLE_MANIFEST
```

Use the external `run_batch.zsh` driver as the directory layout reference:
`prepared/<id>`, `separated/<id>/{sw,individual}`,
`runs/<id>/{sw,individual}`, `mixes/manifest.json`, and `spec.json`.
Freeze a disjoint two-context diagnostic and six-context evaluation cohort
with three mixture conditions each before any held-out inference. Run and
check the diagnostic split, then evaluate the test split once:

```sh
"$P" -m research.keys_route /path/to/experiment tune
"$P" -m research.keys_route /path/to/experiment test
```

The scorer refuses to overwrite an existing split receipt. Retain the per-item
results and failed gates as well as improvements. Synthetic source mixing and
MIDI command labels cannot establish actual live concert or instrument accuracy.

The December 4 confirmation on 18 new mixtures (six held-out independent
backing/keyboard song contexts, each under three conditions) failed the joint
release gate. Individual Mega targets improved mean grouped waveform SDR by
3.28 dB (95% paired context-bootstrap CI +1.62 to +4.97 dB), but raw note F1
changed from 44.79% to 44.95% (+0.16 pp, CI -15.62 to +16.59 pp). All 18 core
route pairs were identical in model identity, delivered audio hashes, raw notes,
events and decoder provenance. These mixes use public source-MIDI Slakh
key/synth stems, MUSDB backing and GuitarSet guitar; no actual MiniFreak or
concert transfer was verified. No route or default was added or changed.
