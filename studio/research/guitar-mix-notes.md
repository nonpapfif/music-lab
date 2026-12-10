# Guitar note recovery from a band mixture

This experiment separates the mixture with the existing Music Copy SW Fixed
(`guitar-bsroformer`) model, then measures the Studio Basic Pitch raw note
candidates. It does not modify separated audio. The external experiment is
`/Volumes/external/music/experiments/accuracy-20261203/guitar-mix-notes`.

## Data and method

Reuse the frozen GuitarSet and Guitar-TECHS/EGSet12 source/audio annotation
manifests, MUSDB18-HQ backing stems, and Slakh live-like SW/Mega estimates. Never
use GuitarSet or Slakh as independent tests: both are listed in the Basic Pitch
[training paper](https://arxiv.org/pdf/2203.09893). EGSet12 and GuitarSet
players 00/01 are development data; the independent performance test uses
Guitar-TECHS P3 official music direct inputs and a fixed subset of the P1/P2
structured direct-input mirror. Each human guitar clip has a distinct MUSDB
backing song. Use only vocals, bass, and drums from the backing, not mixed
`other` (which could contain unlabelled guitar). Limit clips to 30 seconds
from their original sample clock and mix the measured stereo RMS at -8/-4/0 dB
guitar/backing, cycling in the frozen order. Keep the clean contribution and
the mix; do not change their relative timing. These are deliberately controlled
mixtures of real performances, not aligned performances by one band.

References are the original synchronized note annotations of the guitar
performance, clipped to the common clock. Use one-to-one onset and pitch
matching with +/-50 ms and +/-50 cents. Onset+offset also requires
max(50 ms, 20% of reference duration) offset tolerance. Report clean versus
separated estimates, octave and pitch-class errors, and disjoint associations
of remaining extra notes with Slakh labelled accompaniments or clean-guitar
false positives. A label coincidence does not establish causal source identity.
Do not match pitched candidates to General MIDI drum numbers. For the controlled
human mixtures without backing note labels, additionally report residual extra
notes whose true bass/vocal contribution has over four times the harmonic
amplitude of the known clean guitar at the candidate pitch and time. This is
an interference proxy, not a ground-truth vocal or bass transcription.
Use a 10,000-replicate paired composition-cluster bootstrap; do not treat two
players playing the same scale/chord category as independent compositions.

The tuning harness captures the production Basic Pitch output and verifies
the pinned decoder note-for-note. Compare threshold adjustment, onset-peak
entry and short dropout bridging, onset anchoring, pitch-specific harmonic
amplitude comparison against the other aligned stems, and octave correction
outside the standard 24-fret range. SW/Mega posterior ensembles are a
separate Slakh diagnostic: no separation default changes. Do not choose
hard pitch-range rejection or an additional separation model for the shipped
decoder, because arbitrary guitar tuning is not known. Select equal-weight
tuning-domain mean onset F1 with at most one point decline in any tuning
domain and at most two points pooled offset deterioration. Freeze the
selected policy before scoring the independent test. Compare the tuned
Tsumugi worker on development mixtures; its training data are not publicly
enumerated, so do not count its results as independently held out. The
context-adaptive diagnostic applies a selected decoder only when the
ratio of mean framewise peak harmonic amplitudes in guitar and the
strongest competing pitched stem is on one side of a frozen threshold.
Penalize adaptive candidates by 0.005 tuning onset F1 to prefer a simpler
fixed decoder unless the adaptive choice earns that complexity.
Before any independent transcription, freeze a second human-focused policy
using the equal-weight EGSet12/GuitarSet tuning objective, nonnegative onset
change in each human tuning domain, Slakh decline no greater than 0.025, and
the existing pooled offset floor. Report both policies, using a 97.5% paired
interval for either to be eligible for the product (two comparisons).

## Reproduce

Run from `studio/` with the existing development runtime and assets. Set the
external metric environment path for optional mir_eval without changing any
shared model environment. Use new output directories to preserve prior receipts.
Acquire the supervisor's shared GPU/separation lock for **every** separation
run, obey the reservation/queue order and release it at batch completion.

```sh
R=/Volumes/external/music/experiments/accuracy-20261203
E="$R/guitar-mix-notes"
export MCOPY_ASSETS_ROOT="$HOME/Projects/music/music-lab/studio"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$R/transcription-gt/metric-env/lib/python3.12/site-packages:$PWD"

python -m research.guitar_mix_data "$R" "$E"
# Only while owning sep.lock; resume until all human manifests are completed.
python -m research.guitar_mix_notes "$E" --separate --limit-seconds 3150
python -m research.guitar_mix_notes "$E" --cache tune
python -m research.guitar_mix_notes "$E" --tune
python -m research.guitar_mix_notes "$E" --select
python -m research.guitar_mix_notes "$E" --select-human
python -m research.guitar_mix_notes "$E" --cache test
python -m research.guitar_mix_notes "$E" --evaluate test --selection "$E/selection.json"
python -m research.guitar_mix_notes "$E" --evaluate test \
  --selection "$E/selection-human.json" --tag human-focused
python -m research.guitar_mix_notes "$E" --verify-product --selection "$E/selection.json"
python -m research.guitar_mix_notes "$E" --cache overlap
python -m research.guitar_mix_notes "$E" --evaluate overlap --selection "$E/selection.json"
python -m research.guitar_mix_notes "$E" --clean-diagnostic test --selection "$E/selection.json"
python -m research.guitar_mix_notes "$E" --clean-diagnostic overlap --selection "$E/selection.json"

# CPU-only specialist development diagnostic (no MPS).
"$MCOPY_ASSETS_ROOT/environments/musiccopy/bin/python" \
  -m research.guitar_mix_specialist "$E" --cohort slakh --cpu
pytest -q tests/test_guitar_mix_research.py tests/test_guitar_mix_decoder.py
```

The `overlap` split uses the inherited Slakh release test songs for
descriptive training-overlap diagnostics only. See the external `REPORT.md`
and frozen input/model receipts for measured results and limitations.
The frozen sweep scores admission spans before the separately validated live-noise
release refinement. Product verification checks those exact frozen spans, then scores
both current master and contextual admission with the same release refinement enabled
in product-summary.json.

**Correction (2026-12-04; [#63](../../docs/accuracy-claims-corrections.md#pr-63),
[#40](../../docs/accuracy-claims-corrections.md#pr-40)).** The 50 ms onset F1 0.444 to 0.671 partly
reflects an onset tolerance edge. At 100 ms the gain is +0.057 (interval +0.016 to +0.093); P3 music
gains are smaller and clean guitar also improves. The backing contains bass, vocals and drums;
harder Slakh gains +0.055. EGSet12 tuning and P3 may share a performer (not verified). Human-focused
is a second setting on the same 26 items. Basic Pitch likely trained on most GuitarSet audio.
