# Guitar motion evaluation (round two)

Round-one palm-mute detection is independent of the round-two motion candidate. The
normal model-assisted Studio guitar-stem route uses the existing Basic Pitch guitar
decoder, source grid and allocation. Only pull-off passed the independent precision gate. Its cue is available on a
dedicated user-supplied guitar recording whose decoded waveform equals the direct
reference; prepared/bundled/estimated and mix inputs abstain. Aligned/estimated separator outputs and mix-only transcription cannot
emit round-two motion cues until independent labelled separation precision is measured.
All six documented guitar aliases use shared transcription-family resolution.

The experimental detector follows pitch-local normalized autocorrelation across
adjacent decoder fragments, measures motion/return, integer target proximity,
multi-cycle sinusoid fit and onset excitation. Its threshold score is an abstention
gate, not a calibrated probability. A paired cue must refer to two retained monophonic
attacks in the same bar; both must remain on the same realized string, with legal
fret direction and no edited or intervening attacks. Other score content is unchanged.
No bend target is merged by the default path.

## Reproduce frozen candidate and evaluation

Use the Studio interpreter from a worktree, with installed model assets read-only.
Keep all results, input media, datasets and receipts on external storage.
Round-one cached raw note candidates and actual TAB sources are reused where possible.
The full candidate is frozen at commit `d1b434e` (prior to independent scoring);
rejected classes remain research only.

```sh
export MCOPY_ASSETS_ROOT="$HOME/Music/music-lab/studio"
D=/Volumes/external/music/experiments/accuracy-20261203/guitar-technique-2
cd studio
python -m research.guitar_motion_eval "$D/../guitar-technique/tune-idmt" "$D/tune-idmt"
python -m research.guitar_motion_eval "$D/../guitar-technique/tune-p1-di" "$D/tune-p1-di"
python -m research.guitar_motion_eval "$D/../guitar-technique/tune-p1-amp" "$D/tune-p1-amp"
python -m research.guitar_motion_tune "$D" "$D/tuning.json"
python -m research.guitar_motion_eval "$D/data/oslo" "$D/tune-oslo" --oslo-players p01 p04 p06 p08
python -m research.guitar_legato_eval "$D/tune-oslo" "$D/legato-tuning.json" \
  "$D/tune-idmt" "$D/tune-p1-di" "$D/tune-p1-amp"
python -m research.guitar_motion_eval "$D/../guitar-technique/test-p2-di" "$D/test-p2-di"
python -m research.guitar_motion_score "$D/test-p2-di" "$D/eval-test-p2-di" \
  --tolerance .1 --profile profiles/band-live.json \
  --saved "$D/../guitar-technique/final-p2-di-tab/scores"
python -m research.guitar_motion_eval "$D/data/oslo" "$D/test-oslo" --oslo-players p24 p25 p26 p28
python -m research.guitar_motion_score "$D/test-oslo" "$D/eval-test-oslo" \
  --profile profiles/band-live.json --tabcnn
python -m research.guitar_motion_score "$D/data/egipt" "$D/test-egipt-fresh" --extract clips
python -m research.guitar_motion_score "$D/test-egipt-fresh" "$D/eval-test-egipt-fresh" \
  --profile profiles/band-live.json --tabcnn
python -m research.guitar_motion_fixture "$D/synthetic-test" --seed 20261204
python -m research.guitar_motion_score "$D/synthetic-test" "$D/test-synthetic" --extract fixture
python -m research.guitar_motion_score "$D/test-synthetic" "$D/eval-test-synthetic" \
  --profile profiles/band-live.json --tabcnn
python -m research.guitar_motion_score "$D/../separation-sdr/round2" "$D/separation-replay" \
  --separation-replay
make check
```

The external experiment's `SPLIT.md`, `REPORT.md`, exact member-selection metadata,
provenance and per-item JSON retain the results, thresholds, hashes, early alternative
policies and actual score comparisons. The first tuning methods are kept at their
pre-freeze feature receipts; later strict-cycle and step gates use the corresponding
cached feature folders.

IDMT FS/LP are same-player guitar transfers, not independent players; Guitar-TECHS
P2 has pickup-derived timing. New Oslo players are disjoint from tuning players.
Oslo protocol windows identify expected actions but do not give exact note onsets.
EG-IPT is human single-technique clip labels, not timed annotation. Synthetic MIDI-
clock fixtures explicitly simulate pitch motion; they are not recorded guitarists.
Evaluate these endpoints separately, never combine them into a purported note-event F1.
The separator replay lacks technique labels; count candidate marks, not accuracy,
and leave the product origin gate closed. All media and model weights remain outside Git.
