# Guitar motion evaluation (round two)

Round-one palm-mute detection is independent of the round-two motion candidate. The
normal model-assisted Studio guitar-stem route uses the existing Basic Pitch guitar
decoder, source grid and allocation. Pull-off passed the initial observed positive
cohort gate but later failed alternate-picked scale controls (33 false marks,
3.06/min). It is experimental, off by default, and available with explicit
`--guitar-pull-off` on a dedicated user-supplied guitar recording whose decoded
waveform equals the direct reference. Prepared/bundled/estimated
and mix inputs abstain. A prepared session remains ineligible after clock changes,
reopening and rerendering, even if its old analysis has technique evidence.
Aligned/estimated separator outputs and mix-only transcription cannot emit
round-two motion cues until independent labelled separation precision is measured.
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
export MCOPY_ASSETS_ROOT="$HOME/Projects/music/music-lab/studio"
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
Oslo's four correct pull-off windows reproduce the destination pitch, but only one
reproduces the original string/fret pair. EG-IPT has human single-technique clip
labels, not timed annotation. The original 120 DI files contained 12 staccato
controls already evaluated by round-one review before the freeze. Exclude those
exact WAV hash overlaps from the independent claim (108 eligible DI clips, same
3 TP/0 FP/9 FN and F1 .400); retain the 120 mic clips as paired transfer only.
The historical frozen selection and results are preserved. Run
`PYTHONPATH=. python "$D/review-fix-metrics.py"` from Studio to reproduce the
audited split, counts and absolute conditional exact 95% precision intervals.
See the amended external SPLIT.md and REPORT.md. Synthetic MIDI-clock fixtures
explicitly simulate pitch motion; they are not recorded guitarists.
Evaluate these endpoints separately, never combine them into a purported note-event F1.
The prespecified acceptance rules used observed precision, not lower confidence
bounds. The corrected counts pass the original gates, but the precision intervals
are wide. Additional negative-control review of four Guitar-TECHS P2 alternate-
picked scales found 10/12/3/8 wrong pull-off cues (33 in about 647 s, 3.06/min,
over the 0.5/min gate), and ten chord recordings had none. Only the explicitly
opted-in pull-off policy is available. Research replay explicitly enables the
motion writer when comparing that frozen policy. Strict palm-mute remains the
only direct-input default and produced zero marks on the four scales or ten
chord recordings and 405 unique IDMT ordinary controls (312 single-note, 88
chord, 5 excerpts). Exact one-sided 95% upper bound on the probability of a
similar independent IDMT control file having at least one false mark is
1 − 0.05^(1/405) = 0.737%. This is a scoped file-level bound, not population
precision or general note accuracy. See the second review and updated external
REPORT.md for actual default/opt-in CLI replays.
The separator replay lacks technique labels; count candidate marks, not accuracy,
and leave the product origin gate closed. All media and model weights remain outside Git.

## Palm-mute precision extension

The default strict policy uses the same physical damping measurements as the broader
experimental rule, plus an audible attack anchor estimated from a short RMS envelope.
The strict rule requires raw-note/grid distance <= 10 ms and 35%-peak attack/grid
distance <= 20 ms. The broader opt-in rule permits 50 ms and 30 ms respectively.
Both operate on the existing score clock without moving a note. Their note-linked
evidence has distinct method IDs; pre-clock evidence is rejected on reopening.

The primary fresh human onset+pitch benchmark is [AG-PT-set v1](https://zenodo.org/records/10159492),
precisely annotated acoustic-guitar pickup notes. Tuning players 0/1/2, test players
3/4/10; strings 1 and 6, mezzo, palm mute + ordinary/harmonic negative controls.
An additional confirmation on untouched strings 2 and 5 of the same test players
uses a stricter tuning-only policy. It is recording-disjoint, not new-player relative
to the first test. Exact published SHA-256 verification excludes inconsistent files.
The electric P2 and FS/LP captures and normal controls are reused; P2 and FS/LP are
repeated transfer diagnostics, not new independent performances. See external
`PM-SPLIT.md`, `PM-FOLLOWUP.md` and `REPORT.md` for split, hashes, paired
metrics and all failed gates. Never use the test features in tuning.

```sh
D=/Volumes/external/music/experiments/accuracy-20261203/guitar-technique-2
cd studio
python -m research.guitar_pm_precision "$D/data/agpt" "$D/pm/tune-agpt" \
  --selection "$D/data/agpt-selection.json" --split tune
python -m research.guitar_pm_precision "$D/../guitar-technique/tune-idmt" "$D/pm/tune-idmt"
python -m research.guitar_pm_precision "$D/../guitar-technique/tune-p1-di" "$D/pm/tune-p1-di"
python -m research.guitar_pm_precision "$D/../guitar-technique/tune-p1-amp" "$D/pm/tune-p1-amp"
python -m research.guitar_pm_precision "$D/pm" "$D/pm/tuning.json" --tune
python -m research.guitar_pm_precision "$D/pm" "$D/pm/tuning-strict.json" \
  --tune --minimum .95 --min-tp 5 --tight-clock
python -m research.guitar_pm_precision "$D/data/agpt" "$D/pm/test-agpt" \
  --selection "$D/data/agpt-selection.json" --split test
python -m research.guitar_pm_precision "$D/pm/test-agpt" "$D/pm/eval-test-agpt" \
  --policy "$D/pm/tuning.json" --profile profiles/band-live.json --tabcnn
python -m research.guitar_pm_precision "$D/data/agpt-confirm" "$D/pm/test-agpt-confirm" \
  --selection "$D/data/agpt-confirm-selection.json" --split test
python -m research.guitar_pm_precision "$D/pm/test-agpt-confirm" "$D/pm/eval-strict-agpt-confirm" \
  --policy "$D/pm/tuning-strict.json" --profile profiles/band-live.json --tabcnn
python -m research.guitar_pm_precision "$D/pm/test-agpt-confirm" "$D/pm/verified-strict-agpt.json" \
  --verify-product "$D/pm/eval-strict-agpt-confirm" --strict-product \
  --profile profiles/band-live.json
```

The benchmark renders frozen competing policies through the existing note-linked
writer using a controlled research-only legacy evidence method. It separately
replays the **actual production detector and current evidence-method gate** with
`--verify-product`; projected mark identities and written note intervals must
match the frozen candidate. Neither route changes the allocated notes or fingerings.
