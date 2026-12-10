# Ground-truth transcription benchmark

Compare raw note candidates, not Studio's later notation/arrangement or audio-support proxies.
No model weights, datasets, or predictions are tracked in Git.

## Data and execution

Run the commands from `studio/`. Use a separate experiment root on the external SSD.
The preparation command downloads GuitarSet 1.1.0's mono microphone and JAMS archives from a
pinned mirror, checks them against the publisher's MD5s, and selects 120 performer-grouped
recordings. It also downloads a pinned Slakh2100 Redux audio/MIDI mirror: 20 official validation
and 50 official test songs, one rendered bass and guitar stem (when present) per song. The
keyboard cohort rotates the MIDI program families of synth lead, synth pad, organ and piano
with cyclic fallback. The additional synth cohort uses the missing lead and pad stems from
those same songs without duplicating the original keyboard cohort. Slakh excerpts are 30 s, starting one second before the first MIDI note.

Use the existing Studio and Music Copy interpreters read-only. The extra evaluator dependency
lives in a new external environment. The two production interpreters deliberately remain
separate. No paid service or model download is needed.

```sh
E=/Volumes/external/music/experiments/accuracy-20261203/transcription-gt
export MCOPY_ASSETS_ROOT="$HOME/Projects/music/music-lab/studio"
A="$MCOPY_ASSETS_ROOT"
mkdir -p "$E/cache"
export UV_CACHE_DIR="$E/cache/uv"
uv venv --python "$A/.venv/bin/python" "$E/metric-env"
uv pip install --python "$E/metric-env/bin/python" mir_eval==0.8.2 --no-deps
export PYTHONPATH="$E/metric-env/lib/python3.12/site-packages:$PWD"
export PYTHONDONTWRITEBYTECODE=1 NUMBA_CACHE_DIR="$E/cache/numba" XDG_CACHE_HOME="$E/cache"

for ds in guitarset slakh slakh-keys slakh-synth; do
  "$A/environments/musiccopy/bin/python" -m research.transcription_gt.prepare "$E" "$ds"
  "$A/.venv/bin/python" -m research.transcription_gt.evaluate "$E" "$ds" basic
  "$A/environments/musiccopy/bin/python" -m research.transcription_gt.evaluate "$E" "$ds" tsumugi
done
for ds in guitarset slakh; do
  "$A/.venv/bin/python" -m research.transcription_gt.evaluate "$E" "$ds" tabcnn
done
"$A/environments/musiccopy/bin/python" -m research.transcription_gt.rescore "$E" common-guitar
"$A/environments/musiccopy/bin/python" -m research.transcription_gt.rescore "$E" common-keyboard
"$A/environments/musiccopy/bin/python" -m research.transcription_gt.rescore "$E" keyboard-families
"$A/environments/musiccopy/bin/python" -m research.transcription_gt.rescore "$E" sounding-bass
```

Each manifest records split, source and label hashes, reference intervals, recording ID, and the
exact source URL/clip offset for Slakh. Each model run writes raw candidates (Basic Pitch also
retains model activations), per-item scores, tuning selection and summary under
`$E/runs/<dataset>/<model>/`. Keep the same manifest/model for resuming a partially completed
experiment; choose a new output root if changing them. A repeated call reads saved scores when
the requested settings match. The production Basic Pitch decoder is checked for exact
equivalence to the experimental baseline on each inferred item.

MuScriptor is optional and uses its separate interpreter with local weights. For the recorded
package source revision and dependency versions, see the experiment's `provenance.txt`.
Clone the public code into the experiment folder, create a new external environment, and install
its inference dependencies; use the cached `model.safetensors` and sibling `config.json`:

```sh
PYTHONPATH="$E/muscriptor-src:$PYTHONPATH" HF_HUB_OFFLINE=1 \
  "$E/muscriptor-env/bin/python" -m research.transcription_gt.muscriptor_eval \
  "$E" "$WEIGHTS"
```

## Measures and limitations

`mir_eval.transcription.match_notes` uses a 50 ms inclusive onset tolerance, 50 cents pitch
tolerance, and (for onset+offset) max(50 ms, 20% of reference duration) offset tolerance.
Pitch values from GuitarSet JAMS are rounded to MIDI semitones; string indexes and standard
tuning yield fret labels. The strings are compared as one-to-one onset+string+fret matches.
For pitch errors, remove exact-pitch matches, match remaining notes by pitch class (octave
errors), then match remaining onsets irrespective of pitch (wrong pitch class). Report the
remaining missed and spurious notes separately. Test F1 is a macro average across excerpts and
spread is sample standard deviation.

Tune Basic Pitch over frame threshold (0.20, 0.29, 0.38, 0.47), onset peak threshold (0.35,
0.52, 0.70), and minimum active frames (4, 7, 10). Tsumugi's vendor note bias is swept over
0.0, -0.5, and +0.5; checkpoint, allowed instrument IDs and all other settings stay unchanged.
Maximize onset+pitch macro F1 on the tuning split; offset F1 breaks ties, then prefer default.
Individual cohort selections are saved before evaluating their test items. The common guitar
setting is selected from the
equal-weight average of the two guitar tuning-domain scores. The common keyboard setting uses
the two keyboard cohorts analogously. The keyboard-families mode independently selects
settings for piano/organ and synth lead/pad from their pooled tuning items. The pooled and
family analyses use tuning rows only, but some pooling decisions postdate earlier cohort test
scores. An independent prospective confirmation set is needed for a stronger claim.
A secondary bass analysis applies
the [published YourMT3 Slakh octave convention](https://huggingface.co/spaces/mimbres/YourMT3/blob/main/amt/src/utils/preprocess/preprocess_slakh.py)
and never chooses a transposition using estimates or test scores.

GuitarSet is human-performed acoustic guitar with hexaphonic-pickup-derived annotations,
not a commercial electric guitar stem. Slakh is synthesized from MIDI and certain bass
patches sound an octave below the original MIDI. These public corpora may overlap model
training data; the tuning/test split is held out from **threshold selection**, not guaranteed
held out from model training. Basic Pitch's [paper](https://arxiv.org/abs/2203.09893), Table 1, documents
both GuitarSet and Slakh in training (GuitarSet approximately 90%; exact test membership unpublished);
Tsumugi and MuScriptor both disclose Lakh MIDI training ancestry (Slakh's composition source).
Exact membership in these held-out items is unknown, so the public-corpus results are retrospective.
The controlled separated condition below retains the original
Slakh note labels. No listening review, notation-grid postprocessing, or playing feasibility
is assessed by the raw note metrics.

Verify the harness with `make check` (with the evaluator dependency on PYTHONPATH for metric
unit tests).


## Product compatibility

The acceptance criterion is unchanged arranging and rendering from the same already-transcribed
source. The new default audio transcription deliberately changes note candidates and can change
existing profiles' arrangement exports. The independent review confirmed fixed-source
equivalence (26 byte-identical non-PDF artifacts and 10 PDFs with identical decoded page content);
33 of 38 exports changed on the six-piece default audio run. The held-out note accuracy evidence
supports guitar threshold changes, not an assertion of general synth or arranged-score quality.
The original synth gain on Slakh did not transfer to the independent eight-clip macro onset
metric. A pre-#40 admission research replay also regressed pooled onset and full Slakh guide
accuracy; keep #40 admission and #47 release refinement as default. The two calibrated pitch
opt-ins retain #40 admission.

Model eligibility and decoder selection both use transcription aliases, including lead-guitar,
rhythm-guitar, synth-lead, synth-pad and cataloged keyboard labels. The arrangement family and
original layer ID are preserved. Ordinary keyboard labels retain the legacy decoder thresholds.

## Same-clock separated-stem condition

The separated scenario is a deterministic subset of the existing frozen Slakh test items:
three guitar, three synth lead, three synth pad, two piano, two organ, and two bass
(after the priority instruments). The selection uses only label count, distinct song
identity, and aligned active distractor availability, not transcription scores.
For each target clip we retain its original reference intervals and audio sample clock,
add the existing full-length stems of the other broad instrument families at that
exact original offset, and optionally a rendered drum stem from the same public song.
A single common gain avoids clipping. No additional same-family target notes are mixed.
This is a controlled multi-instrument condition, not a commercial or full-song live
mixture. The plan records source identities, common gain, exact original offsets and hashes.

Prepare the plan once, under the same experiment root:

```sh
"$A/environments/musiccopy/bin/python" -m research.transcription_gt.separated "$E" prepare
```

The separator uses the ordinary Studio recording timeline and stem bundle commands.
SW Fixed provides guitar, piano, and bass; Mega-53 provides synth and organ. These
model conditions are intentionally reported separately rather than claiming a single
separator wins. The original frozen note reference is unchanged; the prepared bundle
must retain the exact 44.1 kHz frame count. The chosen isolated settings are applied
without tuning on the separated test set.

Run all covered models only in an authorized, exclusive shared-machine lock window.
Each invocation has a bounded item-boundary deadline (default 35 minutes), and
completed bundle/score receipts are reused. Add `--include-bass` only after the
priority conditions:

```sh
"$A/.venv/bin/python" -m research.transcription_gt.separated "$E" separate
"$A/.venv/bin/python" -m research.transcription_gt.separated "$E" basic
"$A/.venv/bin/python" -m research.transcription_gt.separated "$E" tabcnn
"$A/environments/musiccopy/bin/python" -m research.transcription_gt.separated "$E" tsumugi
PYTHONPATH="$E/muscriptor-src:$PYTHONPATH" HF_HUB_OFFLINE=1 \
  "$E/muscriptor-env/bin/python" -m research.transcription_gt.separated \
  "$E" muscriptor --weights "$WEIGHTS"
```

MuScriptor's original held-out sweep can be resumed with `--minutes 45 --parts guitar keyboard`
and then `--parts bass`. This bounds each invocation without changing the frozen model
configuration or item order. Its cache verifies both the model hash and the input hash.

## Independent new-performance panel

The independent review generated 20 new SoundFont performances after checkpoint publication,
freezing labels and waveforms before inference, and separated ten mixtures made from the
first performance of every patch. Macro onset+pitch / onset+offset F1, historical Basic Pitch
master `8dc32be` (the retained #40/#47 synth path) versus stock Tsumugi:

| Condition | Clips | Basic Pitch | Tsumugi |
| --- | ---: | ---: | ---: |
| Isolated synth | 8 | 0.794/0.360 | 0.982/0.946 |
| Separated synth | 4 | 0.476/0.185 | 0.633/0.507 |
| Isolated piano/organ | 8 | 0.602/0.059 | 0.653/0.653 |
| Separated piano/organ | 4 | 0.475/0.060 | 0.585/0.540 |
| Isolated acoustic guitar | 4 | 0.924/0.502 | 1.000/1.000 |
| SW-separated guitar | 2 | 0.796/0.515 | 0.910/0.868 |

The [December 4 re-audit](../../../docs/accuracy-claims-corrections.md#pr-40) found that raw
decoder macro onset F1 falls from 0.838 to 0.794 with #40 admission. The independent follow-up
compared the actual two release-refined paths (both with #47) on the same panel and full Slakh
cohort. Each pair is onset+pitch / onset+offset F1:

| Condition | #40 admission (retained) | Pre-#40 admission (research) |
| --- | ---: | ---: |
| Eight isolated synth clips, macro | 0.7938/0.3604 | 0.8413/0.3110 |
| Eight isolated band-live guides, macro | 0.8662/0.3173 | 0.9205/0.3059 |
| Same 148 notes, pooled | 0.7908/0.3856 | 0.7738/0.3095 |
| Four separated versions of the same performances, macro | 0.4764/0.1853 | 0.5111/0.1297 |
| Full Slakh 32 synth stems, model notes | 0.2321/0.0678 | 0.1727/0.0366 |
| Full Slakh 32 synth stems, band-live guides | 0.1795/0.0456 | 0.1462/0.0242 |

The eight-clip macro onset gain is sensitive to one clip; removing that clip leaves a mean
onset decline of 0.0082. The pooled result and the broader Slakh guide favor the shipped
decoder. Retain #40 admission with #47 release; the proposed alternative is research-only
and does not alter the historical Tsumugi comparator. The new GM SoundFont domain resembles
Tsumugi's training-render domain. Reproduce the isolated Basic Pitch comparison with the
same frozen panel (new output file):

```sh
"$A/.venv/bin/python" -m research.transcription_gt.synth_default_panel \
  "$E/review/7056648/fresh/frozen.json" /path/to/new-result.json
```

The original tables and score receipts retain their frozen numbers. The follow-up evidence,
including separated and full Slakh replays, is at the external
`claims-correction/review/REVIEW.md`. No human-performed synth is validated.

All four isolated synth patches improved on both metrics; one church-organ patch regressed
in onset F1 (0.344 to 0.181). The new sequences reduce composition overlap risk but two
SoundFonts are not played instruments or microphone recordings. The separated panel reuses
the new isolated performances; it was designed after isolated inference without score-based
exclusions. At the time of this small panel, Basic Pitch remained the default and
all specialists were opt-ins. The later [prospective multi-engine synth panel](../synth-panel.md)
supports automatic Tsumugi on recognized model-assisted Studio synth stems; keys
and guitar remain explicit specialists and MuScriptor stays research-only.
See the external experiment review/REVIEW.md and REPORT.md
for item identities, provenance disclosures, model rankings and limitations.

## Historical specialist comparison

All frozen isolated and controlled-separated items were evaluated. The full results,
paired item/group statistics, device-equivalence receipts, and source hashes reside
in the external experiment REPORT.md and followup-comparison.json. The supported
product opt-ins use stock Tsumugi (bias 0.0); the research tuning selections remain
recorded separately. The Basic Pitch rows below refer to the earlier `36eea5d` decoder,
not the current production baseline. The measured improvement relative to master `8dc32be`
(PR 47 synth release refinement, PR 58 guitar release refinement and PR 63 verified SW
guitar decoder) is recorded separately. Run the current full default path without altering
the frozen parameter sweep or old predictions:

```sh
"$A/.venv/bin/python" -m research.transcription_gt.product_basic "$E" "$E/current-master-8dc32be"
```

Use a new output directory for each revision. It records the current checkout revision,
model hash, all raw note/score rows, and verifies the frozen source, label and separated
bundle identities. The verified SW guitar outputs use the provenance-specific decoder.

- GuitarSet: Tsumugi has the strongest overall onset F1 (0.865 tuned); Basic Pitch
  has the strongest offset F1 (0.553). Acoustic accompaniment improves on both
  metrics with stock Tsumugi, while solo duration F1 declines. On isolated Slakh
  guitar, MuScriptor leads onset F1 (0.789) and Tsumugi leads offset (0.484).
- Slakh synth and piano/organ: Tsumugi leads both pooled metrics (0.372/0.245 and
  0.825/0.616). MuScriptor is worse on isolated synth.
- Controlled separated guitar (three clips): MuScriptor leads onset (0.567),
  Basic Pitch leads offset (0.228), and Tsumugi loses to Basic Pitch on every clip.
  The six separated synth clips favor MuScriptor descriptively (0.298/0.243);
  stock Tsumugi (0.270/0.193) still improves both metrics vs Basic Pitch (0.188/0.081).
  Four separated piano/organ clips are inconclusive. Do not generalize these small
  synthetic conditions to live recordings or switch the default.
- Slakh bass label-register sensitivity: on 49 isolated stems, metadata-corrected
  onset/offset F1 favors stock Tsumugi (0.873/0.829), not the raw octave-shifted MIDI
  score (0.000). On the two separated bass clips the corrected results are mixed.
  The existing `--tsumugi-bass` remains opt-in.

The new `--tsumugi-guitar`, `--tsumugi-synth`, and `--tsumugi-keys` product choices
use the established Music Copy worker, not a new model or checkpoint. Full Studio
real-worker smoke tests exactly reproduce the stock benchmark candidate lists.
MuScriptor remains research-only because its broader isolated results and duration
tradeoffs do not support replacing the product choices. No default stem or note
decoder is changed by the follow-up.

The subsequent [prospective multi-engine synth panel](../synth-panel.md) expands
the new-performance comparison to lead, pad, pluck, synth bass and synth keys,
using four rendering engines and both clean and native Mega-53 separated inputs.
It freezes an explicit default-selection rule before model inference.

**Correction (2026-12-04; [#40](../../../docs/accuracy-claims-corrections.md#pr-40),
[#66](../../../docs/accuracy-claims-corrections.md#pr-66)).** GuitarSet local test items likely
overlap Basic Pitch training; Slakh test membership is unresolved and one validation/test pair
shares an MSD song. GuitarSet and Slakh test sets were reused across rounds.
