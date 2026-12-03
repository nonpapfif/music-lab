# Guitar events, round three

This research harness follows the frozen split and gates in the external experiment directory
`/Volumes/external/music/experiments/accuracy-20261203/guitar-technique-3`.
It uses the whole-stem contour and decoded-note events rather than treating each decoder fragment
as a new physical attack. There is no new runtime option unless the actual TAB gate passes.
The research admission temporarily enables the existing motion projection and writer for the
candidate method, not the default or saved-source product path. It compares stripped TAB
and allocation with a control from the same note set. Bend modifications are measured
separately against the unmerged decoded notes.

Run from Studio using the installed development interpreter and assets:

```sh
export MCOPY_ASSETS_ROOT="$HOME/Music/music-lab/studio"
E=/Volumes/external/music/experiments/accuracy-20261203/guitar-technique-3
python -m research.guitar_event_data "${E%/*}" "$E/features/train" "$E/data/oslo-manifest.csv" train
python -m research.guitar_event_data "${E%/*}" "$E/features/validation" "$E/data/oslo-manifest.csv" validation
python -m research.guitar_event_train "$E/features/train" "$E/model"
python -m research.guitar_event_score "$E/features/validation" "$E/model/model.json" "$E/validation-bend" bend
```

Use the external inventory and checksums to verify every reused recording and label.
The previous round's IDMT and Guitar-TECHS raw note receipts are reused; compare a sample
with the current installed Basic Pitch model. Oslo data and window labels are taken from
the existing training and validation folders, excluding publisher-flagged duplicates.
The new-player Oslo inventory is CRC-checked against the publisher archive central
directory; the full archive is not downloaded. EG-IPT filename parsing uses publisher
clip classes, not exact onset labels. Do not run final-test detectors before freezing.
The external REPORT.md records outcomes, commands, and missing validation.

The development experiment also ran two different model families with recording-grouped
cross-validation, a separate confirmed held-target extension for bends, and a stable-plateau
plus independently measured attack-clock vibrato admission. Keep the same frozen gate
when comparing these policies. Reproduce the actual TAB tables with:

```sh
python -m research.guitar_event_score "$E/features-v1/validation" "$E/model-v1/model.json" "$E/validation-v1" all
python -m research.guitar_event_extension "$E/features-v1/validation" "$E/model-v1/model.json" "$E/validation-v1/bend/per-item.json" "$E/validation-v2-bend"
python -m research.guitar_event_score "$E/features-v1/validation" "$E/model-v1/model.json" "$E/validation-v2-vibrato" vibrato --strict-vibrato
python -m research.guitar_event_train_score "$E/features-v1/train" "$E/model-v1/model.json" "$E/train-score"
python -m research.guitar_event_report "$E" "$E/VALIDATION-TABLES.md"
```

The score harness uses the pinned TabCNN posterior once per recording to preserve the actual
string/fret allocator decisions. Clock and subtype constraints are evaluated after notation.
The actual paired comparator removes only the new evidence text from a score built on the
same notes, and requires identical allocation. Note onset and interval F1 compare the
separate merged and unmerged spans. The new held-target/clock policies do not alter any
existing product path.
