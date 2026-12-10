# Full-song structure accuracy

The section estimator uses the existing prepared-audio bar clock. The audio-based path is
enabled for recordings of at least 60 seconds with 12–1024 bars and measurable activity.
Short passages, silence and unusually long grids retain the earlier phrase/activity estimator.
The measured recording identity, bars, note-grid subdivisions and stem audio are unchanged.

The spectral path aggregates 12 pitch classes, 13 MFCCs, seven band-activity values and
spectral flux over beats and bars. Independent normalized novelty views at 4, 8 and 16 seconds
feed a bar-aligned duration decoder. A normalized recurrence graph groups similar section
sequences. The repeated prominent group is the chorus candidate. Other functional names
combine recurrence and position with an offline multinomial role model. Names remain
candidates and the model can abstain. A shared repeat group describes acoustic recurrence.
Lyrics and musical form still require listening review.

Optional Studio source phrases provide measured hook counts and an additional distance for
similar passages. The phrase-distance blend was tested on tuning songs. The selected estimate
uses the spectral grouping and preserves the phrase evidence as supporting information.
The optional source must match the exact prepared audio and bar clock.
Existing prepared bundles retain their published section revision. Prepare a new bundle to
evaluate a new section estimator on the same source.

The timeline records the established activity/phrase section ranges as `key_sections`.
Both direct and prepared Studio sources use those ranges for regional key estimation.
This preserves the master key windows and printed key signatures on identical audio and
note evidence. The rehearsal map and the key estimator have independent evidence.

## Reproduce the benchmark

The external experiment contains the public audio, original annotations, hashes, frozen song
lists, acquisition and tuning scripts, and results:

```text
/Volumes/external/music/experiments/accuracy-20261203/structure/
```

The primary song list is `frozen-strict.json`. It includes human structure annotations from
SALAMI's Live Music Archive and RWC Popular/Isophonics subsets, and Harmonix v1.1. The data
receipt documents the version-matching and duration checks for each source. Audio and
annotations stay outside Git.

From `studio/`, use the already installed Studio interpreter and an external environment
containing mir_eval 0.8.2 (the accuracy round's transcription metric environment is sufficient).

```sh
experiment=/Volumes/external/music/experiments/accuracy-20261203/structure
export MCOPY_ASSETS_ROOT="$HOME/Projects/music/music-lab/studio"
export PYTHONPATH=/Volumes/external/music/experiments/accuracy-20261203/transcription-gt/metric-env/lib/python3.12/site-packages
"$MCOPY_ASSETS_ROOT/.venv/bin/python" -m research.structure_accuracy \
  "$experiment/frozen-strict.json" "$experiment/cache" --split test \
  --evaluate "$experiment/reproduction.json"
```

If the prepared cache is absent, run the same command without `--evaluate` first. The
evaluation uses the same prepared audio, bar grid and energies for the original
`section_candidates` and current `estimate_sections` paths.
Boundary detection uses one-to-one mir_eval matching at 0.5 and 3 seconds, with track endpoints
trimmed. Pairwise frame clustering uses 100 ms samples. Functional accuracy is measured
against the seven requested role classes; abstentions on an annotated role count as misses.
For SALAMI-derived annotations, coincident parsed function labels are resolved using the
last human annotation row at the timestamp. Earlier human rows have zero duration.
Simultaneous roles on that row are retained together. Each reference frame counts once
toward overall functional accuracy and accepts any explicitly annotated role. Per-role
denominators can overlap. Fitting uses divided frame weight across simultaneous roles;
tied dominant segment roles share the segment training weight.
The JSON includes per-song metrics, group and role predictions, macro means, spread,
and paired song-bootstrap 95% intervals.

See the experiment's `REPORT.md` for results, frozen model and annotation hashes, tuning
comparisons and dataset limitations. Run `make check` for offline regression and static checks.

**Correction (2026-12-04; [#53](../../docs/accuracy-claims-corrections.md#pr-53)).** The 84-song
boundary F3 0.269 to 0.595 and pairwise F 0.468 to 0.597 reproduce, but trivial baselines are
stronger than master (10 s grid F3 0.357; whole-song segment pairwise F 0.474). Role accuracy 0.443
versus constant chorus 0.326. Isophonics artists may overlap tune/test.
