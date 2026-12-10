# Transcription migration inventory

The recorded source for extracted code is
[rearrange at d0c40cb](https://github.com/nonpapfif/rearrange/tree/d0c40cb5ab97d6ef4f90dbf2e5519ae0c9467c45).
Historical runs now live under `/Volumes/external/music/archive/rearrange/runs` and
`/Volumes/external/music/archive/music-copy-lab/runs`. The historical Music Copy Lab local HEAD was
`3a52dd6ad510b45aaf4cbbe54a214a83d94a5c77`. Keep the evidence with its input, constraints, and
review records. Archived component-local data is under `/Volumes/external/music/archive/projects/`;
references inside archived records may still name their original paths.

| Task | This checkout | Original execution or evidence |
| --- | --- | --- |
| Note grid, harmonic voice candidates, transient percussion, acoustic effect/difficulty measurements and source MIDI | `acoustic/` and `stem_transcription.py` | Rearrange `acoustic/`. The original source acquisition and separation controller is at `acoustic/analyzer.py` in the pinned revision. |
| Legacy timekeeping and section evidence | `source.json` reads prepared bars and section estimates from [Recording Timeline](recording-timeline.md) | Rearrange `acoustic/rhythm.py` and the extracted recording-timeline project. |
| Known-answer attacks and pitch matching | `acoustic/quality_fixture.py`, `acoustic/guitar_reference.py`, `tests/test_audio_accuracy.py` | Run `python -m acoustic.quality` or the complete EGSet12 evaluation `python -m checks.guitar_accuracy` from `studio/` with the required dataset and models. |
| Basic Pitch | `acoustic/note_model.py` | Model at `studio/models/basic-pitch/nmp.onnx`. SHA-256 `2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec`. [Spotify source revision](https://github.com/spotify/basic-pitch/tree/fa5997af0a8210982619003269994a1be25eddf3) |
| Tsumugi note candidates and score engraving | `musiccopy/transcription/audio_worker.py` | `studio/vendor/tsumugi`, `studio/models/transcription`, `studio/environments/musiccopy`, and `studio/tools/lilypond` for engraving. |
| TabCNN fret and string candidates | `musiccopy/transcription/transcribe_tabcnn.py` and the migrated decoder tests | `studio/models/transcription/tabcnn-gpfx/tabcnn-gpfx.onnx`. [Original pilot notes](https://github.com/nonpapfif/rearrange/blob/d0c40cb5ab97d6ef4f90dbf2e5519ae0c9467c45/docs/tabcnn-pilot.md) |
| MuScriptor, model comparisons and vocal pilots | Historical source and evidence links below | Legacy isolated runtime. Model or pilot labels are machine evidence and listening review remains unresolved. |
| Paused guitar research | Separate source checkout `local-data/paused-guitar-source` when restored | Tagged repository and restart guide below. |

## Local workers

Run from `studio/`. Tsumugi uses the existing `environments/musiccopy/bin/python` and the
[Studio assets root](music-copy.md#runtime-and-assets). No path override is needed in the
main checkout. From another worktree or checkout, run
`export MCOPY_ASSETS_ROOT="$HOME/Projects/music/music-lab/studio"`.
The TabCNN pilot used a separate `environments/muscriptor` environment that is not installed
on this Mac. Run its example only after restoring that optional runtime as described in
[the pilot notes](tabcnn-pilot.md).

```sh
"${MCOPY_ASSETS_ROOT:-$PWD}/environments/musiccopy/bin/python" \
  -m musiccopy.transcription.audio_worker \
  transcribe --input /path/to/guitar.flac --part guitar --output runs/tsumugi/notes.json

environments/muscriptor/bin/python -m musiccopy.transcription.transcribe_tabcnn \
  --input /path/to/guitar.flac \
  --model "${MCOPY_ASSETS_ROOT:-$PWD}/models/transcription/tabcnn-gpfx/tabcnn-gpfx.onnx" \
  --start 32 --duration 10 --output runs/tabcnn-example
```

Tsumugi emits JSON machine candidates for supported parts. TabCNN emits JSON, per-string MIDI,
and raw frame evidence in NPZ. It covers standard tuning and frets 0–19. Compare only equivalent
passages using the recorded model, input and output hashes. Tabs with other tunings, bends,
mutes or slides still require direct musical evidence.

## Saved pilots and recovery

- The historical MuScriptor package snapshots were named
  `muscriptor-environment-audit-2026-10-30` and `muscriptor-environment-setup-2026-10-30`.
  MuScriptor is not installed in the current layout. The original environment and launcher
  were `environments/muscriptor` and `environments/run-muscriptor` in the old checkout.
  The checkpoint cache resides on the external volume at `/Volumes/external/rearrange/models/transcription/muscriptor`.
  [Model terms and original verification write-up](https://github.com/nonpapfif/rearrange/blob/d0c40cb5ab97d6ef4f90dbf2e5519ae0c9467c45/docs/automatic-verification.md)
- Score-linked and solo-guitar audit runs are also on
  `/Volumes/external/T7/music/MusicCopyLab/runs`. Mount the original volume before using
  their metadata, checksums or material. The score-analysis checkout documents score PDF review.
- The paused Guitar Transcription Lab source is tagged `pause-2026-11-01-v2` at
  `7c446b4d9181727997c0c3d178e42f2e0444be76`. It is historical research on effected guitar.
  Private release state and large assets retain their documented recovery route.
  [Pinned source](https://github.com/nonpapfif/guitar-transcription-lab/tree/7c446b4d9181727997c0c3d178e42f2e0444be76)
  [Pinned restart guide](https://github.com/nonpapfif/guitar-transcription-lab/blob/7c446b4d9181727997c0c3d178e42f2e0444be76/docs/restart.md)
