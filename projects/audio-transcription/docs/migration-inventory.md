# Transcription migration inventory

The recorded source for extracted code is
[rearrange at d0c40cb](https://github.com/nonpapfif/rearrange/tree/d0c40cb5ab97d6ef4f90dbf2e5519ae0c9467c45).
On this host its checkout is `/Users/elsholtzia/Music/rearrange`. Historical Music Copy runs
are under `/Users/elsholtzia/Music/music-copy-lab/runs`. The corresponding Music Copy Lab local
HEAD is `3a52dd6ad510b45aaf4cbbe54a214a83d94a5c77`. These historical files remain an evidence
source and should be kept with their input, constraints, and review records. The ignored
`local-data/sources/` directory also links to selected runs and model assets on this host.

| Task | This checkout | Original execution or evidence |
| --- | --- | --- |
| Note grid, harmonic voice candidates, transient percussion, acoustic effect/difficulty measurements and source MIDI | `acoustic/` and `stem_transcription.py` | Rearrange `acoustic/`. The integrated source acquisition and separation controller remains at `acoustic/analyzer.py` in the original checkout. |
| Legacy timekeeping and section evidence | `source.json` reads prepared bars and section estimates | Rearrange `acoustic/rhythm.py` and the extracted recording-timeline project. |
| Known-answer attacks and pitch matching | `acoustic/quality.py`, `checks/guitar_accuracy.py`, `checks/test_audio_accuracy.py` | Rearrange `python -m acoustic.quality` and the complete EGSet12 evaluation `python -m checks.guitar_accuracy` remain runnable from the original checkout with its dataset and models. |
| Basic Pitch | `acoustic/note_model.py` | Model at `rearrange/models/basic-pitch/nmp.onnx`. SHA-256 `2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec`. [Spotify source revision](https://github.com/spotify/basic-pitch/tree/fa5997af0a8210982619003269994a1be25eddf3) |
| Tsumugi note candidates and score pilot engraving | `musiccopy/transcription/audio_worker.py` | `rearrange/vendor/tsumugi`, `rearrange/models/transcription`, the original `environments/musiccopy`, and local LilyPond for engraving. |
| TabCNN fret and string candidates | `musiccopy/transcription/transcribe_tabcnn.py` and the migrated decoder tests | `rearrange/models/transcription/tabcnn-gpfx/tabcnn-gpfx.onnx`; saved pilot and environment evidence under `kick-back-tabcnn-test-2026-10-30`. [Original pilot notes](https://github.com/nonpapfif/rearrange/blob/d0c40cb5ab97d6ef4f90dbf2e5519ae0c9467c45/docs/tabcnn-pilot.md) |
| Independent model agreement | `musiccopy/verification/check_real_score.py` and native-candidate source | Original `prepare_score_pilot.py` and `supervisor.py` own frozen-input preparation and supervised runs. Saved score-pilot data live under the historical Music Copy Lab run roots. |
| Keyboard staff and TAB output checks | `musiccopy/verification/check_keyboard_staff.py` and `check_tablature_export.py` | Use the same LilyPond tool bundle and audio worker runtime. |
| MuScriptor, model comparisons and vocal pilots | Historical source and evidence links below | Legacy isolated runtime. Model or pilot labels are machine evidence and listening review remains unresolved. |
| Paused guitar research | Separate source checkout `local-data/paused-guitar-source` when restored | Tagged repository and restart guide below. |

## Local workers

Run from this checkout. `legacy_python` refers to the earlier worker environment with the
required model libraries. Tsumugi uses `environments/musiccopy/bin/python`. TabCNN uses
`environments/muscriptor/bin/python`. The engraving checks use `.venv/bin/python`.
`legacy_root` points to the verified local assets checkout
`/Users/elsholtzia/Music/rearrange`. Set `MCOPY_ASSETS_ROOT` explicitly to load its vendor code,
checkpoints and tools. The prior isolated environment and models are local assets.

```sh
MCOPY_ASSETS_ROOT="$legacy_root" "$legacy_python" -m musiccopy.transcription.audio_worker \
  transcribe --input /path/to/guitar.flac --part guitar --output runs/tsumugi/notes.json

"$legacy_python" -m musiccopy.transcription.transcribe_tabcnn \
  --input /path/to/guitar.flac \
  --model "$legacy_root/models/transcription/tabcnn-gpfx/tabcnn-gpfx.onnx" \
  --start 32 --duration 10 --output runs/tabcnn-example
```

Tsumugi emits JSON machine candidates for supported parts. TabCNN emits JSON, per-string MIDI,
and raw frame evidence in NPZ. It covers standard tuning and frets 0–19. Compare only equivalent
passages using the recorded model, input and output hashes. Tabs with other tunings, bends,
mutes or slides still require direct musical evidence.

The legacy verification command reads an existing frozen run and evaluates it with the native
macOS sandbox. It never starts the development supervisor. The local tests exercise its scoring
criteria with fixed notes.

```sh
python -m musiccopy.verification.check_real_score \
  --run /path/to/frozen-score-pilot --output runs/score-model-agreement
MCOPY_ASSETS_ROOT="$legacy_root" "$legacy_python" -m musiccopy.verification.check_keyboard_staff
MCOPY_ASSETS_ROOT="$legacy_root" "$legacy_python" -m musiccopy.verification.check_tablature_export
```

## Saved pilots and recovery

- MuScriptor KICK BACK excerpts are in `kick-back-muscriptor-test-2026-10-30`. This run holds
  the inference scripts, comparisons, logs, and notes. The matching package snapshots are in
  `muscriptor-environment-audit-2026-10-30` and `muscriptor-environment-setup-2026-10-30`.
  The installed MuScriptor runtime is `rearrange/environments/muscriptor`. Its prior launcher
  is `rearrange/environments/run-muscriptor`. The checkpoint cache resides on the external
  volume at `/Volumes/external/rearrange/models/transcription/muscriptor`.
  [Model terms and original verification write-up](https://github.com/nonpapfif/rearrange/blob/d0c40cb5ab97d6ef4f90dbf2e5519ae0c9467c45/docs/automatic-verification.md)
- `kick-back-tabcnn-test-2026-10-30` includes raw and Viterbi candidates and the comparison with
  MuScriptor. `music-models-kickback-20261118` preserves ROSVOT/RMVPE and MOSS records.
  GPT and Hydrogen pilot results remain in the same run root for comparison.
- Score-linked and solo-guitar audit runs are also on
  `/Volumes/external/T7/music/MusicCopyLab/runs`. Mount the original volume before using
  their metadata, checksums or material. The score-analysis checkout documents score PDF review.
- The paused Guitar Transcription Lab source is tagged `pause-2026-11-01-v2` at
  `7c446b4d9181727997c0c3d178e42f2e0444be76`. It is historical research on effected guitar.
  Private release state and large assets retain their documented recovery route.
  [Pinned source](https://github.com/nonpapfif/guitar-transcription-lab/tree/7c446b4d9181727997c0c3d178e42f2e0444be76)
  [Pinned restart guide](https://github.com/nonpapfif/guitar-transcription-lab/blob/7c446b4d9181727997c0c3d178e42f2e0444be76/docs/restart.md)
