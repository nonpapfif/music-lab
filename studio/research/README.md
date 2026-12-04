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

## Authored DI / hardware-reamp ground-truth checks

The report-only `real_guitar_gt` harness evaluates the user's eight-bar 90 BPM guitar exercise.
No production default is changed. It preserves the original TAB, creates separate audio-inferred
pitch labels for two disputed passages, and excludes those passages from the supported string/fret
score. The five DI takes and all three 36-scene Out 3 capture sets are read only. The hardware
captures reuse the same P1 performance, so they are paired conditions, not independent players.
The four muted downstrokes in bar 6 are not pitched note labels.

Run from `studio/` with the installed Studio interpreter. Set `TAB`, `DI`, and `QC` to the
original authored text, five-take directory, and dated Bank 7 directory. Use a new external root.

```sh
export MCOPY_ASSETS_ROOT="$HOME/Music/music-lab/studio"
P="$MCOPY_ASSETS_ROOT/.venv/bin/python"
E=/Volumes/external/music/experiments/accuracy-20261203/real-gt-new
mkdir -p "$E"/{base,cache,tmp,logs}
export NUMBA_CACHE_DIR="$E/cache/numba" TMPDIR="$E/tmp"
"$P" -m research.real_guitar_gt freeze "$TAB" "$DI" "$QC" "$E"
"$P" -m research.real_guitar_gt_verify "$E"
"$P" -m research.real_guitar_gt evaluate "$E"
SCRIPT="$PWD/research/real_guitar_gt.py"
(cd .. && git archive cb6621b studio | tar -x -C "$E/base")
(cd "$E/base/studio" && PYTHONPATH="$PWD" "$P" "$SCRIPT" evaluate "$E" --base)
```

For each generated `mixes/<scene>.wav`, prepare `prepared/<scene>` using
`python -m recording_timeline --input ... --title <scene> --bpm 90 --first-downbeat 0 --steps-per-beat 4`.
Under the shared separation queue/lock, run `python -m stem_analysis separate` with the prepared
manifest, `separated/<scene>`, `--model bs-roformer-sw-fixed-installed --targets guitar`.
Rerun both evaluate commands with `--condition mix`. Incomplete manifests are not scored.
The product master path obtains its native verified SW guitar route from the manifest;
the base path consumes the same verified stem as an ordinary supplied guitar.
The paired branch/commit, input/model hashes, and exact execution commands belong to the external
report.

```sh
"$P" -m research.real_guitar_gt rescore "$E"
"$P" -m research.real_guitar_gt rescore "$E" --base
"$P" -m research.real_guitar_gt_report "$E"
```

`note-items.csv` and `NOTE-RESULTS.md` use only completed pairs. The onset tolerance is 50 ms,
pitch tolerance 50 cents, and offset tolerance max(50 ms, 20% of the reference duration).
The full offset label is the written gate, with a separate waveform-confirmed abrupt-cut
sensitivity. The actual TAB MusicXML is parsed for exact position and technique cues.
The optional `real_guitar_motion_replay.py` file can replay the failed round-three candidate
policy from its historical source commit (502cf698) with the frozen model and this new DI only.
It does not select thresholds or open the archived detector holdouts.

## New recording kit evaluation

The on-demand capture kit is prepared under
`/Volumes/external/music/experiments/accuracy-20261203/recording-kit/`. Start with its
`START-HERE.md` and checklists. It contains a fixed `kit.json`, note-only MIDI, click tracks,
capture metadata, and confirmed guitar label CSVs. The recorder uses Logic and the existing
hardware manually. No hardware, separation or paid service is invoked by the evaluator.

From the current Studio checkout, use the installed interpreter without reinstalling assets:

```sh
export MCOPY_ASSETS_ROOT="$HOME/Music/music-lab/studio"
KIT=/Volumes/external/music/experiments/accuracy-20261203/recording-kit
"$MCOPY_ASSETS_ROOT/.venv/bin/python" -m research.recording_kit \
  "$KIT" "$KIT/scores-20261204" --synth-variants
```

Alternatively, open the kit's `score.command` after integration. Set `MUSIC_LAB_ROOT` to
the reviewed worktree when testing before integration. Choose a fresh output directory
for each invocation. The generators in `research.recording_kit_assets` can produce the
clicks and MIDI from `kit.json` in a fresh kit directory with the declared source MIDI;
they refuse to overwrite existing assets.

Capture names are `captures/<id>--di.wav`, `--qc.wav`, `--hw.wav`, and `--v.wav`.
The first sample is the excerpt's first beat after the count-in. The WAV must contain exactly
the declared excerpt duration plus two seconds of tail, within ±50 ms. The scorer reports
an incorrect bounce interval as pending instead of aligning it to predictions. The label file for a guitar
take is `labels/<id>.csv`, one row per pitched note using zero-based quarter-note `beat`,
`duration_beats`, string (1 high E through 6 low E), fret (0–21), and optional
space-separated `technique`. Use fractional beat numbers for swing or subdivisions.
An independent human confirmation or transcription of the played TAB is necessary;
the nine song templates begin empty. The authored eight-bar control is included.
Synth labels are the actual `midi/<id>.mid` note-on/off events, not a claim about the
original recorded song notes. Do not send any edited version without updating that
input first. Set the capture metadata row's `confirmed` to `yes` only after verifying
the take follows the reference and the listed route. Record the measured residual
transport latency in milliseconds (zero after compensation), not patch attack time.
A QC recording must reuse its confirmed DI, and matched hardware/V patch pairs use
the same exported patch file under `patches/`.

The default validation split reserves both DI and QC for all five guitar takes involving
P5, ZERO or scenes 7F/7G (18 validation captures, 10 reserved). The versioned kit keeps
each complete performance in one split and rejects validation using a declared or recorded
reserved pickup. Record the actual DI pickup code in the metadata `setup` field.
All allocation and metadata split names are checked before any WAV or label is read.
Unversioned historical synthetic diagnostic fixtures retain their original split layout.
The separately explicit `--split holdout` is reserved for later authorized confirmation.
The command freezes audio/label/patch identities before inference, uses the same
Studio default raw analysis and actual exported TAB path as real-gt, and optionally
compares the ranker and combined synth decoder on each identical capture.
It writes `FROZEN.json`, `PROVENANCE.json`, `REPORT.md`, `results.json` and per-item
analysis/TAB receipts. Successful complete selected input exits 0; incomplete or failed
items, including malformed TAB/MIDI or incorrect bounce lengths, are listed and exit 2
while valid captures continue. An invalid split or split mismatch rejects the manifest
before inference. The report compares one-to-one 50 ms onset and 50-cent pitch,
max(50 ms, 20% duration) gate-offset, exact string/fret, printed palm-mute and technique
reachability. The timing labels are the declared score/MIDI clock with a fixed
recorded latency adjustment, not separately measured guitar acoustic attack or release.
Raw-note metrics use the adjusted clock; the main written TAB comparison uses the
nominal grid, with audio-clock TAB metrics retained in the result JSON.
Paired deltas use one song cluster per song and omit an interval when only one song
is represented. Do not use these small within-player direction checks as population
accuracy claims.

Tsumugi, separated dense mixes, and direct tone-feature recovery remain separate
experiments. Run any heavy inference only in the shared queue/lock window.
The synthetic fixture in `tests/test_recording_kit.py` checks click timing, MIDI,
freeze/holdout behavior, matching and report rendering without hardware or model inference.
Run `make check` to verify Studio.

## Replaying finished musician QA packages

The package QA replay reads the saved source and profile from each completed package receipt.
It does not rerun separation or note models. It writes a new package with the canonical
score-facing chord chart, source paths resolved against the producer, and explicitly labeled
machine guides. A changed sounding allocation is re-rendered; an unchanged one retains
the original notation and audio. Original tone evidence and agent receipts remain read-only.
The replay checks MiniFreak spans in the written MusicXML (including held notes) and every
realized cell using the performed setup and its declared register, chord events against the
score cues, PDF parsing, and guide/individual track
sample clocks. These checks do not establish musical correctness by ear.

Run from `studio/`, using a new external output directory:

```sh
python -m research.package_qa_replay /path/to/frozen-qa-receipts \
  /path/to/original-rehearsal-packages /path/to/new-packages
```

Each receipt must identify the original arrangement review under `inputs.review.json`.
Group A and B delivery callers must copy the canonical variant chart (or invoke
`arrangement.score.markings.publish_score_chart` for a legacy variant), not rebuild
a chart from ensemble candidates. The helper copies an existing canonical file verbatim.
The optional Sleepwalk synth supplement is kept separate and unverified. See the new
`summary.json` and each package's `qa-receipt.json`, `README.md`, and checksum catalog.

## Rehearsal MiniFreak song suggestions

`research.minifreak_song_suggestions` uses the saved recording and refined section evidence
from the 14 December 5 rehearsal packages. It is an audition workflow, not a benchmark of
ground-truth synth sources. It freezes the original and prepared source hashes, section map
hashes, installed Mega-53 model identity and the exact prepared clock. A full-song separation
retains named synth, digital piano, organ, piano, brass, strings, bowed strings, bells,
grouped keys and bass/guitar/vocal/drum controls. The grouped keys output is a diagnostic,
never treated as an independent synth.

Run from `studio/` with the existing assets environment and a fresh external result root:

```sh
export MCOPY_ASSETS_ROOT="$HOME/Music/music-lab/studio"
py="$MCOPY_ASSETS_ROOT/.venv/bin/python"
exp=/Volumes/external/music/experiments/accuracy-20261203/minifreak-suggestions-new
mkdir "$exp"
"$py" -B -m research.minifreak_song_suggestions "$exp" --stage freeze \
  --packages /Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages
# Acquire and release the supervisor's sep.queue / sep.lock lease for each separate job.
"$py" -B -m research.minifreak_song_suggestions "$exp" --stage separate --song vaundy-zero
"$py" -B -m research.minifreak_song_suggestions "$exp" --stage prepare --song vaundy-zero
# Copy the frozen factory-list.json and factory-hashes.json from the original
# experiment, checking their source hashes. These are the recorded product-default bank.
"$py" -B -m research.minifreak_song_suggestions "$exp" --stage match --song vaundy-zero \
  --tone-python "$HOME/Music/music-lab/tone/.venv/bin/python"
"$py" -B -m research.minifreak_song_suggestions "$exp" --stage evaluate --song vaundy-zero
```

The six-second windows are screened by RMS, mix-relative RMS and worst same-sample correlation
with the named non-keyboard model outputs. These uncalibrated measures are warnings about
quiet or overlapping signals, not a source-purity or presence classifier. Two exposures per
song are selected before note inference or preset rendering, prioritizing existing song-note
anchors when they pass the guard, then a named synth and different sections. The existing
Basic Pitch ONNX synth decoder estimates a MIDI performance for each selected excerpt; sources
may contain layering, bleed, reverb and bent pitches. Boundary-crossing notes are excluded.
The MIDI uses 120 BPM solely as a time encoding. Neither the inferred pitches nor the
section names are human ground truth.

The matcher uses the unchanged default factory ranking and full refinement, then the explicit
adaptive refinement with the same reference/MIDI, frozen product-default bank, and shared
render cache for that section. The evaluation stage requires complete reloaded A/B receipts
and verifies the recorded WAV and preset hashes. It reports the product score and descriptive
mean 1/24-octave spectral transport from the fresh reloads. An edited patch is preferred only
if the product reload evidence supports improvement and its transport beats the retrieval
baseline. No metric is a perceptual preference or original patch identification. The exported
files are new, byte-verified VST3 preset copies; acoustic instrument approximations and
low-level or buried targets require musician review. No hardware or default changes are made.
