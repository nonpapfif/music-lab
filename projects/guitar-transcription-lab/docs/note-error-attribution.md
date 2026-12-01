# Network and decoder error attribution

## Scope and provenance

Audit the six frozen primary v2 models: two temporal conditions and three seeds. Do not
select the latest or best-looking model. Reuse six GuitarSet development performances in
four audio conditions, seven legacy noise fixtures, and 24 new equal-RMS noise controls.
This yields 55 cases per model and 330 model/case analyses. Save checkpoint hashes, case
waveform hashes, source fingerprints, raw probability caches and individual reports under
`runs/note-diagnostic-v1/`. Audio, weights and raw reports remain local and ignored.

BN2 recordings and four control seeds are marked calibration. Jazz3/SS1 recordings and
eight different control seeds are marked audit. All guitar recordings are existing
development material. They are not an independent test set. Source labels are not
human-reviewed. Oracle-head substitutions are diagnostic and cannot run on unknown audio.

## Confirmed failure paths

The v2 decoder creates events at activity threshold crossings even without an onset peak.
Across the three long-context models and all four guitar conditions, 14,147 false events
start this way, versus 3,999 false events at onset peaks. Activity edges account for 78.0%
of false events; 85.9% of the events created at those edges are false. These overlapping
audio variants are not independent trials. Wrong network activity and the permissive
decoder interact; this is not a claim that all such errors come from the decoder alone.

Replace exactly one network head with source-derived labels while leaving the decoder and
other heads unchanged. On the four audit recordings in drive, pooled across three frozen
long-context models:

| Head substitution | Onset F1 | Onset-and-offset F1 |
| --- | ---: | ---: |
| None | 0.374 | 0.215 |
| Frame activity | 0.809 | 0.578 |
| Onset | 0.476 | 0.310 |
| Offset | 0.374 | 0.266 |

Frame activity is the largest observed bottleneck in this ablation. Substitutions are
not additive causal percentages and do not establish an attainable model score.

The training noise generator draws its band-pass upper cutoff only from 3,300-6,500 Hz.
The legacy troublesome fixture uses 700-2,200 Hz. Positive guitar filtering has another
range. This is a confirmed coverage gap in the code. With the same white-noise realization
and the same -55 dBFS RMS, changing only the upper cutoff from 5,000 to 2,200 Hz changes
the frozen long-context models' mean audit false-event rate from 0 to 385.6 per minute.
The narrow rate averages eight four-second realizations per model, not one minute of
independent recorded noise. This supports a bandwidth-dependent network failure; the
next training experiment tests whether matched negatives reduce it.

## Decoder ablations and decision

Add `scripts/event_decoder.py` as a research candidate. Its strict form requires an onset
peak plus nearby activity, except for a left-censored event at recording start. An optional
supported-edge form accepts an activity rise only if nearby onset evidence exceeds a
second threshold. Both retain one-frame notes, reattacks and offset evidence. Neither
silently changes `note_model.decode_notes` or the primary evaluation metric.

On the same drive audit cohort:

| Decoder | Precision | Recall | Onset F1 |
| --- | ---: | ---: | ---: |
| Original | 0.331 | 0.429 | 0.374 |
| Strict onset, frame 0.5 / onset 0.6 | 0.632 | 0.306 | 0.412 |
| Supported edge 0.2, frame 0.5 / onset 0.6 | 0.565 | 0.344 | 0.428 |

False events decrease, but valid notes also disappear. Do not promote the candidate as a
default fix. Keep its metrics beside the original decoder so a precision gain cannot hide
recall loss. The threshold grid and these iterative development checks do not establish
calibrated probabilities. No listening validation or original-song accuracy is claimed.

## Matched-negative training experiment

Use `config/note-noise-research.json` and separate `runs/note-noise-v3` / `models/note-noise-v3`
directories. Reuse the worker with explicit paths rather than loading incompatible v2
resume state. The two arms share the long-context architecture, initial parameters,
foreground crops, gains, labels, optimization and noise choices. Only the filter range of
band-pass negative examples differs:

- `wide_negatives` retains the original 3,300-6,500 Hz upper-cutoff range.
- `matched_negatives` shares the exact filter-drawing function used on positive guitars.

For both arms, positive filter draws use low cutoff 100-1,800 Hz and high cutoff between
`max(1000, 1.4 * low)` and 6,500 Hz. This covers narrower and wider examples. Other negative
families, counts, RMS ranges and loss weights remain equal. The shared foreground change
means v3 scores should not be treated as a controlled comparison to historical v2 scores.

Pair seeds 71001, 71002 and 71003 for six primary models, each with 3,000 steps. Later
blocks repeat with new paired seeds. Keep original-decoder scores as primary. Also record
the supported-edge 0.2 candidate from the same probabilities without automatic promotion.
Track clean/drive/filtered/quiet-guitar recall and both note F1 measures. Eight new fixed
noise-control seeds provide 32 seconds each of equal-RMS wide and narrow noise. Repeated
noise modes aggregate total events and duration; they must not overwrite earlier samples.

The legacy training batches remain byte-identical in three checked seed/step examples
when the new filter flags are absent. No packages, datasets, paid services or external
AI calls are added. Preserve v2 checkpoints, reports and stopped status in place. Its
exact source is saved in `runs/note-diagnostic-v1/v2-worker-source.tar` from Git revision
`91994f4d9cbbc8b5908e239e1900021fb3030fc2`. Do not resume those checkpoints with changed
source; fingerprints deliberately reject that combination.

## Commands

```bash
.venv/bin/python -m scripts.note_diagnostics
.venv/bin/python -m scripts.note_negative_service start
.venv/bin/python -m scripts.note_negative_service status
.venv/bin/python -m scripts.note_negative_service stop
```

The diagnostic command needs the six completed v2 primary models. It is a finite local
analysis. The new LaunchAgent runs only local training/evaluation and resumes saved v3
state. It replaces the stopped v2 service. Do not run both GPU workers together.
[Background service details](local-worker.md).

## Training-fit audit

`scripts/train_generalization.py` compares the six frozen primary v3 checkpoints. Evaluate
all 24 training recordings and six development recordings with the same full-recording
pipeline. Reproduce the same clean, drive, band-pass and quiet-drive conditions. Report
pooled note F1, recording-macro F1, frame-cell F1 and the candidate decoder separately.

Also regenerate the exact training batches at steps 0, 500, 1000, 1500, 2000, 2500 and
2999 for each checkpoint's seed and arm. Use the same augmentation procedure on development
recordings. Separate foreground and background weighted BCE. Window note proxies come
from quantized target maps; full-recording metrics use raw source labels. They are
different reference protocols and should not be equated.

The three matched-negative checkpoints give these means:

| Evaluation | Training performances | Development performances |
| --- | ---: | ---: |
| Clean onset F1 | 0.742 | 0.353 |
| Drive onset F1 | 0.719 | 0.329 |
| Drive onset-and-offset F1 | 0.563 | 0.197 |
| Drive onset recall | 0.992 | 0.460 |
| Drive recording-macro onset F1 | 0.728 | 0.417 |
| Sampled-window frame-cell F1 | 0.887 | 0.537 |
| Sampled-window foreground weighted BCE | 0.0277 | 0.8868 |

All three seeds show a training/development gap. It persists with recording-macro weighting
and in four-second windows, so neither one dense reference recording nor full-recording
window merging alone explains it. Models learn the training performances; generalization
to the held-out player and sheet IDs is the dominant observed weakness. The design changes
player and music together, so it does not isolate timbre, player, style or label quality.
Training fit is not perfect: the original decoder still adds false events. The candidate
improves training drive onset F1 to 0.814, but development reaches only 0.427 with lower recall.

Only 3 of 1,426 development notes have a semitone pitch absent from training. Unseen pitch
labels alone cannot explain the gap. Some pitches have sparse training counts, which
remains a separate distribution issue. Source annotations are not human-reviewed.

Recomputed development counts and metrics exactly reproduce 288 stored historical values
from the six checkpoints. These three-seed means are a frozen audit cohort, not the larger
replication average reported separately. No models are fitted or selected by this audit.
The run stores metrics in `runs/train-generalization-v1/report.json`, a status file and a
log. It creates no audio, probability caches or checkpoint copies.

## Storage inventory

The initial project-folder snapshot on November 1, 2026 at 09:57 KST contains 26,775 regular
files with 2.276 GB of file lengths. Symlinks are counted separately without following
external targets. This is a project-folder count, not the entire Music directory. APFS
clones/compression mean file lengths are not unique physical disk usage.

| Folder | Regular files | File lengths, decimal MB |
| --- | ---: | ---: |
| `.venv` | 25,014 | 825.0 |
| `data` | 167 | 642.4 |
| `models` | 37 | 102.6 |
| `runs` | 1,205 | 660.4 |
| Other source, Git and tool caches | 352 | 46.0 |

Across `models` and `runs`, 82 model/checkpoint files total 205.7 MB; these overlap the
folder rows above and must not be added again. The largest analysis cache folder is
`runs/note-diagnostic-v1`, about 436.6 MB. The active v3 run was only about 7.4 MB at the
snapshot; it keeps bounded checkpoint slots and adds small completed-trial reports.

Git managed 55 source/document/configuration files before this audit. The new audit script
and its tests add two managed files. Installed dependency files dominate the file count.
The initial inventory plus the audit report, status and log total four output files of
about 1.5 MB. Source code, Python/tool caches and Git objects are counted separately.
