# Paused research snapshot: November 1, 2026

The user paused this independent model-development project. No production model or usable
original-song transcription was delivered. All local research workers are stopped.

## Final stopped state

- Source before documentation changes: `f5863b4c4d96b9c617d21f4d367a2f200921eb7c`.
- Experiment: `matched-negative-band-v3` on Apple MPS, with no LLM or external AI API calls.
- Completed trials: 182, each an independent 3,000-step model, forming 91 paired seeds.
- Partial trial: zero-based index 182, `wide_negatives`, stopped at step 2,775.
- Total v3 training updates: 548,775 across independent trials.
- `models/note-noise-v3/latest.pt` retains model, optimizer, CPU RNG and resume counters.
- Checkpoint and source/data/config fingerprint agree. The partial trial is excluded from
  completed-model means. Exact GPU replay after restoration is not guaranteed.
- Research, simulation, v2 and v3 services are unloaded. Persistent STOP markers are saved.

Machine-readable evidence is in [pause-snapshot.json](pause-snapshot.json). Archive integrity
is recorded in [archive-manifest.json](archive-manifest.json). All raw reports, caches,
checkpoints and logs are in the private release, rather than Git history.

## Findings

The final 91-pair comparison keeps the original decoder as primary. Each value is the
arithmetic mean of per-model development metrics over the same six performances.

| Metric | Wide-band negatives | Matched-band negatives |
| --- | ---: | ---: |
| Clean onset F1 | 0.3816 | 0.3821 |
| Driven-guitar onset F1 | 0.3613 | 0.3629 |
| Driven-guitar onset precision | 0.2919 | 0.2952 |
| Driven-guitar onset recall | 0.4802 | 0.4753 |
| Driven-guitar onset-and-offset F1 | 0.2145 | 0.2194 |
| Filtered-guitar onset F1 | 0.3734 | 0.3742 |
| Quiet driven-guitar onset F1 | 0.3729 | 0.3740 |
| Controlled narrow-noise false events per minute | 432.59 | 38.63 |
| Pop-noise false events per minute | 30.40 | 36.84 |

Matched negatives reduce the controlled narrow-noise mean by about 91.1%, while guitar
onset F1 changes little. The narrow-noise statistic scales eight fixed four-second clips
to a per-minute rate. It is not a minute-long recording or a general noise guarantee.
Seed variance remains large: the matched arm's worst narrow-noise result is 1,194.375
events per minute. Pop-noise results worsen. The candidate decoder gives driven-guitar
onset F1 0.4550 in the matched arm, with a precision/recall tradeoff; it was not promoted.

An earlier frozen audit of the three primary matched-negative models found training drive
onset F1 0.7195 versus development 0.3286. Foreground weighted BCE was 0.0277 versus 0.8868.
The gap persists in short windows and recording-macro scores. Models learn the training
performances but generalize poorly. Player and musical content change together across the
split, so timbre, player, music and label quality are not isolated causal explanations.
This three-model audit is a different cohort from the 91-pair replication mean above.

The frozen v2 attribution audit found 78% of false events began at activity edges. Wrong
network activity and permissive decoding interact. Substituting source-derived frame
activity raised drive onset F1 from 0.374 to 0.809 in that diagnostic. This is an oracle
ablation, not attainable transcription accuracy. Stricter decoding removed false events
but also valid notes. See [the full attribution report](note-error-attribution.md).

## Completed work and remaining gaps

Completed infrastructure includes a pinned Python environment, source/hash manifests,
range-based public-data acquisition, deterministic experiment plans, resumable workers,
noise controls, event-decoder comparisons and finite generalization diagnostics.
The automated suite has 72 tests. Test success validates those checks, not musical quality.
All 72 tests, Ruff lint/format checks and mypy passed again during pause preparation.

The performance subset contains 30 GuitarSet recordings, about 15.72 minutes and 6,044
source notes. Twenty-four recordings train and six develop. Player 05 remains reserved.
Labels are source-provided and algorithmically checked, not human reviewed.

Continuous bends/slides/vibrato, performed-versus-effect attribution, reliable distorted
strums, multiple-guitar separation and playable TAB generation remain unfinished. No
untouched final test, successful KICK BACK transcription or listening sign-off is claimed.
The old synthetic experiments and failed cases remain preserved as research evidence.

## Preservation and local retirement

The private [pause release](https://github.com/nonpapfif/guitar-transcription-lab/releases/tag/pause-2026-11-01-v2)
holds all `runs/` and `models/` files, including the 330 probability caches, source snapshots,
optimizer resume state, generated fixtures and historical logs. Data metadata, labels,
contours, prepared note banks, environment versions and four LaunchAgent definitions are
also preserved. The 30 prepared GuitarSet waveforms are preserved byte for byte. Their
floating-point WAV PEAK chunks contain creation timestamps, so rebuilding sample-identical
audio alone changes file hashes and breaks the exact saved-manifest verification.
Definitions are reference material and must not be installed automatically.
The archive contains 1,439 project files totaling about 933.6 MB before compression.
Its exact compressed size and complete SHA-256 are recorded in the archive manifest.

Downloaded public source audio/MIDI, the virtual environment, package caches and Git copies
are excluded. [Download sources](download-sources.json) records archive URLs, selected ZIP
members, source checksum declarations and local file hashes. No external pretrained model
was required by this standalone project. Its custom weights are unique release artifacts.

The local retirement procedure verifies the uploaded release by downloading it again,
checks the complete asset and every archived file, verifies a fresh repository clone and
performs an isolated restoration check. Only then does it move this project's checkout
and four installed LaunchAgent definitions to Trash. MusicCopyLab, shared Python/tool
installations and secrets outside this repository are outside the retirement scope.

## Resume decision

Restore and inspect the saved state before starting another job. Repeating the same small
CNN experiment has low expected value. First compare commercial guitar transcription on
the same representative clips. If independent development still has value, prioritize
crossed player/content evaluation, broader real performances and diverse reamped tones.
The current split cannot identify which of those changes fixes generalization.

Relevant precedents are [Ti-hFT](https://arxiv.org/html/2504.07406v1),
[effect-aware guitar TAB training](https://arxiv.org/html/2405.14679),
[SynthTab](https://arxiv.org/html/2309.09085v4) and [GAPS](https://arxiv.org/html/2408.08653v2).
Commercial comparison candidates are [Guitar2Tabs](https://klang.io/guitar2tabs/),
[Melodyne](https://www.celemony.com/en/melodyne/what-is-melodyne) and
[MIDI Guitar](https://www.jamorigin.com/products/). These are future comparison targets,
not products tested or purchased by this project.
