# Guitar technique evaluation

The model-assisted guitar stem path in `acoustic/transcription.py` reuses the existing
Basic Pitch candidates and source sample clock. Pitch-local normalized autocorrelation
measures continuous pitch, and short-window energy and attack measurements characterize
the excitation. Only the palm-mute gate is enabled in the product. A score of at least
one means the feature thresholds passed; it is not a calibrated probability.

Only a retained monophonic source attack with compatible guitar fingering receives the
note-linked `P.M.` mark. The TAB PDF includes a step and string cue; staff and
TAB MusicXML include `technical/other-technical`. This is evidence, not a verified playing instruction.
The rendered guide remains unchanged. No marks are inferred from an unseparated mix,
an old saved source without evidence, or the DSP-only note path. The frozen vibrato candidate
failed the independent-player precision gate and is not printed. Bend, slide, legato,
dead-note and harmony effects are not silently encoded as other techniques.

## Reproduce

Use the Studio interpreter from a worktree, with the installed model assets read-only.
Keep the archives, extracted media, feature caches and outputs on external storage.

```sh
export MCOPY_ASSETS_ROOT="$HOME/Music/music-lab/studio"
D=/Volumes/external/music/experiments/accuracy-20261203/guitar-technique
cd studio
python -m research.guitar_technique idmt "$D/data/idmt/IDMT-SMT-GUITAR_V2/dataset2" "$D/tune-idmt" --group AR_
python -m research.guitar_technique techs "$D/data/p1/P1_techniques" "$D/tune-p1-di" --capture directinput
python -m research.guitar_technique techs "$D/data/p1/P1_techniques" "$D/tune-p1-amp" --capture micamp
python -m research.guitar_technique tune "$D/tune-idmt" "$D/tune-p1-di" "$D/tune-p1-amp" "$D/tuned-policies.json"
python -m research.guitar_technique techs "$D/data/p2/P2_techniques" "$D/test-p2-di" --capture directinput
python -m research.guitar_technique_score "$D/test-p2-di" "$D/eval-p2-di" --tolerance .1 --profile profiles/band-live.json --tabcnn
python -m research.guitar_technique_score "$D/test-p2-di" "$D/eval-p2-di-50ms" --tolerance .05
python -m research.guitar_dead_note "$D/tune-idmt" "$D/dead-tune"
python -m research.guitar_dead_note "$D/data/IDMT-SMT-GUITAR_V2.zip" "$D/dead-controls" --prepare-controls
python -m research.guitar_dead_note "$D/dead-controls" "$D/dead-eval-controls" --policies "$D/dead-tune/summary.json"
make check
```

The IDMT V2 archive's internal description identifies dataset 2 (not the landing page's
dataset 1) as the playing-technique set. All three dataset 2 guitars were played by
Christian Kehling; AR belongs to tuning, FS and LP to secondary, same-player hardware
transfer. Guitar-TECHS P1 is tuning and P2 is the player-disjoint test. P1/P2 DI and
amp captures of the same exercises are paired, not new players. MIDI pickup timing
and clip-level class assumptions are less precise than IDMT's note-event XML.
IDMT labels muted plucking, which is mapped to the palm-mute hypothesis; Guitar-TECHS
explicitly names palm-muting exercises.
The score harness uses a fixed 120 BPM grid4 without label alignment, saves actual TAB
MusicXML, compares its unmarked notes to the no-marks control, and reports 50 ms or
100 ms pitch/onset matches and offset tolerance max(50 ms, 20% of reference duration).
The paired intervals resample whole recordings and fixed 16-second blocks.
The single independent Guitar-TECHS player has only one exercise recording per class, so
the block interval is conditional on this player's recorded performances.

For the separated-audio replay use the existing separation worker's frozen 24 tracks:

```sh
python -m research.guitar_technique_score \
  "$(dirname "$D")/separation-sdr/round2" "$D/separation-replay" --separation-replay
```

These audio renders lack human technique labels; report mark counts, not a technique
false-positive rate. An optional labelled-mixture preparation command is
`python -m research.guitar_technique_mix` (see its arguments). Running a large separator
requires the shared experiment lock.

The detector was selected through physical features, regularized logistic models and
multi-feature threshold grids on tuning only. The report under the external experiment
folder records the exact selections and test results. The full two-class candidate is
frozen at commit `664b1f8`; only its palm-mute rule passed the independent precision gate.
The independent onset-only dead-note experiment (`research.guitar_dead_note`) does not add
notes or infer their strings. Raw-note candidates and feature
values are machine evidence; neither the review nor a player's musical judgement is
inferred from these measures.

## Data provenance

- [IDMT-SMT-Guitar V2](https://zenodo.org/records/7544110), CC BY-NC-ND 4.0.
  Publisher MD5 `06796e08731bccffaed6ae59361486e4`.
- [Guitar-TECHS](https://zenodo.org/records/14963133), v1, CC BY 4.0.
  P1 techniques MD5 `18634a41a6db5a8de10d07eb3122a872`, P2 techniques MD5
  `f4189251ce50be25f06a173b2c2bba00`.
- [EG-IPT](https://zenodo.org/records/15205644), v1, CC BY 4.0, class-labeled
  isolated clips. Selected archive members can support clip-level evaluation only.
- [Guitar Style Dataset](https://zenodo.org/records/10075352), CC BY 4.0, class-labeled
  exercise clips. Exploratory clip-level methods do not provide timed ground truth.

There is no license or dataset content embedded in the source tree beyond these references.
Use the publisher archives and keep source hashes with the experiment receipts.
