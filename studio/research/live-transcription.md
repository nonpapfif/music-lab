# Live-condition transcription benchmark

This offline benchmark tests raw Basic Pitch notes and the actual Studio chord/key
analysis on paired clean and live-like excerpts. It does not measure listening
quality or recommend a change to delivered stem audio.

## Data and execution

Use the existing experiment folders from the 2026-12-03 round on the external
SSD. No audio or model download is needed.

- GuitarSet v1.1.0: mono microphone audio and JAMS from the chord benchmark.
  Note annotations are human performance labels. Chords use the manually
  verified accompaniment annotations and key uses the lead sheet. Choose 24
  deterministic comp examples from players 00–02, progressions 1–2, for tuning.
  Test all 30 comp examples from players 03–05, progression 3. Clip to the first
  20 seconds. The repeated transposed progression is not 30 independent works.
- Slakh2100 Redux: the frozen separation round-2 split (8 validation, 24 test
  songs; aligned 15-second excerpts). Use the official all-source MIDI archive
  already acquired by the arrangement worker. Check MIDI instrument programs
  and order against the metadata, and group rendered MIDI sources by guitar,
  piano/organ/synth (keys), and synth. The latter overlaps keys. Exact-set
  chord labels exclude unsupported or ambiguous pitch-class sets from the
  comparable duration. MIDI key signatures, where present and unchanging, are
  a symbolic diagnostic, not verified keys. Slakh notes are rendered MIDI,
  not human-instrument ground truth.
- Three additional Slakh round-1 clean/live pairs contain actual cached
  separation outputs, but their parquet source clips were independently
  cropped. A common bass-aligned MIDI clock is invalid. Recover each source's
  individual offset from its waveform against the full source, require a
  unique correlation of at least 0.90, and shift its MIDI notes independently.
  Exclude ambiguous target labels and chord references if any pitched source
  is unaligned. The resulting symbolic labels describe an artificial
  cross-section mixture, not the original song. The full SW stems are replayed
  through the Studio analyzer; Mega synth is a separate diagnostic. The
  round-2 live-only SW/Mega outputs are also scored.

The generator is pinned to the separation worker's source revision
`59dd1d0284836f55c10d844ad93ec651dd138578`. Export the two files to the experiment
root, even if the live separation branch is not merged into the benchmark
checkout. The harness validates their SHA-256 values and the frozen upstream
render receipts.

```sh
BASE=/Volumes/external/music/experiments/accuracy-20261203
E="$BASE/live-transcription"
PY="$BASE/tempo-key/venv/bin/python"
R=59dd1d0284836f55c10d844ad93ec651dd138578
mkdir -p "$E/renderer/research"
for f in separation_benchmark live_separation_conditions; do
  git show "$R:studio/research/$f.py" > "$E/renderer/research/$f.py"
done
cd studio
export MCOPY_ASSETS_ROOT="$HOME/Projects/music/music-lab/studio"
export PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME="$E/cache" NUMBA_CACHE_DIR="$E/cache/numba"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
"$PY" -m research.live_transcription "$E" prepare
"$PY" -m research.live_transcription "$E" tune
"$PY" -m research.live_transcription "$E" refresh-selection
```

The clean, room, crowd, bleed, AAC, Opus and composite live conditions reuse the
previous renderer. Composite Slakh mixes reuse its original frozen AAC/Opus
renders. For target note decoding, Slakh proxy stem estimates use independently
rendered target audio with target-relative crowd noise and a fixed 0.125 RMS
fraction of other instruments in the bleed/composite conditions. These proxies
are controlled note-input ablations, **not** separation-model predictions.
No original or stem is modified. The actual separator output comparisons are
separate.

The baseline must be the harness commit preceding any product change. Capture
the exact Basic Pitch inference calls, sweep decoder settings (four frame
thresholds, two attack thresholds, three minimum durations, plus master),
and compare the original waveform with stationary noise, local broadband
noise, late-tail and combined suppression. The two detector features measure
local broadband energy and the stationary spectral floor. Select the best
mean noisy tuning onset F1 gain subject to a threshold above every clean
tuning feature. The broadband ratio excludes frames with negligible energy
in the measured band. The refresh command records the selection before
refresh and reuses the same tuning scores with the final feature definition.
Never tune on the test rows.

After freezing `selection.json`, run:

```sh
"$PY" -m research.live_transcription "$E" test
"$PY" -m research.live_transcription_harmony "$E" harmony --split test
"$PY" -m research.live_transcription_harmony "$E" separated
"$BASE/separation-sdr/eval-venv/bin/python" -m research.live_transcription_round1_alignment "$E"
"$PY" -m research.live_transcription_harmony "$E" round1
"$PY" -m research.live_transcription_summary "$E"
"```

Test inference and harmony may be sharded by `--dataset guitarset` and
`--dataset slakh`; then run the unsharded command to assemble cached rows.
Test score receipts are under `test/<song>/<condition>/<target>/` and
`harmony/<song>/<condition>/`. Summary JSON includes means, sample standard
deviation, wins/losses, clean-to-condition losses and paired percentile
intervals from 5,000 song-group bootstrap samples (seed 20261203).

Use mir_eval 0.8.2 one-to-one note matching with inclusive 50 ms onset
tolerance, 50 cents pitch tolerance, and offset tolerance of max(50 ms,
20% of duration). Exclude the first 100 ms of a clip from both reference and
estimated onsets to avoid cut-edge ambiguity. Chords use the actual printed
four-step grid marks and duration-weighted majmin/sevenths. Keys use the
standard mir_eval weighted score. For GuitarSet, the chord/key analyzer uses
the supplied guitar route. For Slakh ablations, it uses the mix-only DSP
route (no additional model separation).

See the external `REPORT.md` and `provenance.txt` for actual results, source
hashes, accepted policy, and limitations.

The optional prospective human-only confirmation uses the initial experiment's
progression-1 human tuning scores and a newly unused set of 30 progression-2
performances (players 03–05). It freezes a new clean-gated crowd/composite
policy before replay. Run `python -m research.live_transcription_confirmation
"$E" prepare` followed by `test` with the same root. The original and
confirmation predictions remain separate. This is a follow-up experiment
motivated by the first pilot, not a retrospective replacement of its held-out
scores.

The separate prospective release-only experiment tunes on progression-2
human tuning clips, then evaluates 30 unused progression-1 performances
from players 03–05. It matches candidate endings to nearby same-pitch
baseline attacks without introducing or moving attacks, and clips each
release to the next same-pitch onset. It measures onset+offset F1 with
identical onset lists as a hard guard. Run
`python -m research.live_transcription_release "$E" prepare`, then
`test`. The selected policy and held-out results are under `$E/release`.

The fixed-grid spectral-noise follow-up (`research.live_harmony_noise`) uses
the existing analyzer source JSON. Run `tune`, then `test` after freezing
the selection. It compares chord evidence without changing the master note
grid or its key prior; it separately scores the denoised waveform's key.
Neither human nor Slakh chord results justified a default change.

The initial release-only guitar policy is superseded by the stationary-floor guard
following independent review. The onset-changing policies remain unadopted. The
guard uses the original broadband cutoff plus the upper three-quarter point of the
tuning gap between clean Slakh and noisy human stationary-band flatness, and half
the minimum noisy-human band-floor power ratio. With the product commit, run
`python -m research.live_release_guard "$E" tune` to reproduce the frozen guard
and `clean` and `human` to replay the prior clean and noisy held-out cohorts.
The earlier release-candidate hash verification applies only to the pre-review
product. The original benchmark must be replayed at the preceding harness commit
to retain its master comparison.
Run `research.live_transcription_release "$E" separated` at the harness
commit to evaluate the frozen policy on saved separator outputs. The
`harmony --tag master` and `harmony --tag product` stages must run at the
respective commits to compare actual Studio chord/key output on clean and
composite release-confirmation clips. The `transfer` stage runs only at the
product commit and scores the original Slakh guitar proxy cohort against its
cached master metrics.

**Correction (2026-12-04; [#58](../../docs/accuracy-claims-corrections.md#pr-58), [#40](../../docs/accuracy-claims-corrections.md#pr-40)).** The human audio is GuitarSet acoustic, augmented with fixed-seed synthetic stationary noise and IR; not real concerts. Thirty composite clips scored 22.00% to 38.36%; no change for room-only, claps or speech babble. Final guard design followed earlier inspection of test/clean scores. Basic Pitch likely trained on most GuitarSet clips. Style-cluster t-interval +5.43 to +27.28 pp.
