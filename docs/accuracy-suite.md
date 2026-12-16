# Local accuracy regression suite

## Purpose and execution

The offline suite gates selected frozen metric floors first registered for PRs #38–50
(2026-12-03), and records their explicitly refreshed measurements on the pinned master
revision in the lock. Coverage extends through PR #77's frozen synth panel, with reviewed compatibility receipts for PR #67, the PR #71 bass decoder and PR #74 printed key signatures. The current lock is refreshed on master da65212 (after #124), including the reviewed MiniFreak keybed trade-offs from #84 and #86 and the #124 tab-strings trade-off: narrower same-pitch guitar shapes lower agreement with the recorded fingering (tab_f1 at most -0.0075) while pitch scores and violations are unchanged. It measures current production code with the same
reference labels, source clocks, frozen models, and test partitions as the original
experiments. The baseline is not automatically reset when a metric changes.

Run from the repository root, including from a secondary worktree:

```sh
export MCOPY_ASSETS_ROOT="$HOME/Projects/dev/music-lab/studio"
python3 -B tools/accuracy_suite.py
python3 -B tools/accuracy_suite.py --full
python3 -B tools/accuracy_suite.py --area vocal-fx --area guitar-fx
# Only after acquiring the shared heavy-model lock:
python3 -B tools/accuracy_suite.py --full --heavy --area tsumugi --area synth-panel
```

The root command (Python 3.11+) invokes the installed Studio and Tone Python
3.12 environments with the **executing worktree's source**, not the main
checkout's code. Studio's frozen metric dependency is `mir_eval==0.8.2` from
the existing `transcription-gt/metric-env`. No environment sync, installation,
network API, download, device operation, or new separation inference is performed.
All runs use new SSD output directories; prior runs are read-only. Ordinary fast/full runs never load Tsumugi. Both optional
heavy areas require an exclusive shared sep.lock owned by the invoking checkout.
The owner line must contain the invoking checkout's directory name, a literal
`PID` field, and a live owner PID. Use that checkout name in the queue.
Do not run it while another heavy job is reserved or active.

`--full` uses every case in the registered full test partitions below. Fast mode
chooses the first three cases per cohort after sorting SHA-256 of the case ID,
except eight vocal FX clips and twelve guitar FX clips per cohort, both integration
arrangements, all five integration transcription clips (guitar and synth), and all
MiniFreak RMS partitions and saved synth rank matrices.
The alias guard visits all 19 pitched labels in both modes.
The fresh synth mixture condition keeps all 18 queries and all eligible
candidates. Sampling is independent of recorded scores. It never selects
based on the current prediction.

## Data and benchmarks

The default data root is `/Volumes/external/music/experiments/accuracy-20261203`.
All paths in this table are relative to that root. `tools/accuracy/20261203.json`
contains the two frozen selections' baseline means and counts, SHA-256 of each
external immutable inventory, and model hashes. Its `moved_from` map rewrites checkout paths
recorded in those inventories after the checkout moved; hashes are still compared. The referenced inventories
contain the complete case IDs, exact per-case recorded metrics, and SHA-256 of
the source/label manifests, actual files, frozen prediction or feature receipts,
and external calibration models used. They are intentionally stored on the SSD.

| Area | Full registered cases and evidence | Executed path |
| --- | --- | --- |
| transcription-gt | GuitarSet 80, Slakh guitar 50, bass 49, keys/organ 38; `transcription-gt/*-manifest.json` | Actual Basic Pitch CPU inference and one-to-one transcription scoring. Bass uses the additional octave-folded precision, recall and F1 floors; raw-label metrics remain historical diagnostics. Synth's post-PR #47 raw ground truth is covered below. |
| score-loss | Grid4: 80 human GuitarSet, 20 Slakh guitar, 20 bass, 38 keys and 32 synth; explicit grid2: 80 GuitarSet. `score-loss/round2/review-fix`, `score-loss/re-review-final` | Re-arrange the hash-checked, already-transcribed source at the original grid using both stock profiles; score emitted guide MIDI and independently audit physical shapes. |
| arrangement-cover | 24 Slakh passages; `score-loss/round2/review-fix/mixed-final` | Re-run the real difficulty-evidence, core-first coverage path. Score core/non-band matches, transitions, F1 and constraints. The updated baseline is after PR #46, not PR #38's superseded old-field result. |
| tempo-key | 460 raw benchmark clips (GTZAN 240, GuitarSet 120, GiantSteps 100), 10 frozen stem-evidence clips in eight configurations, 22 regional clips; `tempo-key/key-only` | Current global key candidate path, including abstention, exact and MIREX weighted scores. Full mode additionally replays the frozen stem and regional research configurations. PR #39 stopped the separate tempo experiments. |
| chords | 120 GuitarSet supplied-auto and 120 DSP mix, 24 each Slakh DSP grid2/grid4 and retained auto grid4; three progression-disjoint folds of 40 performances per route; `chords/review-fixes/final` | Both modes run the actual current AudioAnalyzer from the identical audio/stems, including upstream note and timing evidence. Full runs all 312 raw pipeline cases and the frozen disjoint-fold weights (no refit). Score exact markings, majmin/sevenths/root and segmentation. |
| tab-strings | Independent DI music (12), amplifier microphone (12), mirror (28), EGSet12 (12) at grid4, plus EGSet12 (12) at grid2; `tab-strings/independent` | Replay the exact note and TabCNN evidence through the live string optimizer on every frozen source; microphone recordings have a separate frozen 12-case denominator. Both modes additionally reanalyze one shortest labeled independent music and one mirror recording from raw audio, to check the front-end integration without letting an unrelated transcription change invalidate the optimizer-only comparison. EGSet retains the original cached source protocol. |
| synth-duration | 32 reused Slakh lead/pad test stems; `synth-duration/product-test` | Re-run current Basic Pitch synth decoding on the fixed original clock and measure raw plus both profiles' sounding guide MIDI onset, release, duration and sustain. |
| vocal-fx | 168 full and active, 98 phrase full and active, 25 paired clean and separated, 64 fresh harmony and 32 separated harmony; `vocal-fx/revision-2` | Re-extract features from the identical renders, score frozen schema-3 calibration, presence F1 and harmony interval. |
| guitar-fx | 560 PB, 240 AU, 120 separated; `guitar-fx/round2` | Re-extract four-second audio-window features; score the selected opt-in version-2 model (common presence, subtype, native-unit MAE on comparable predictions, predicted coverage, tolerance and joint family/tolerance coverage). Failed originals stay in denominators. |
| minifreak-match | 96 selected presets, 94 eligible measured reload pools; `minifreak-match/test-6db*` | Run the actual production RMS validation calculation on every real five-vs-five relabeling (23,688 per endpoint) and true edit group. No fresh plugin render or hardware validation. |
| synth-tone | Historical 58 clean, 33 mix, 33 separated queries; fresh 64 clean, 18 mix, 18 separated; Round 2 243 and Round 3 216 separated queries; `synth-tone/cached`, `data-5.1.2`, `round2/test`, `round3/test` | Fresh mixed audio measures the production shared ranking, and the actual opt-in separated runtime ranks the frozen feature matrix. Full also re-extracts historical and fresh audio features and rebuilds both separated pair matrices from the saved stem batches. |
| song-agent | 4 keys, 5 notes, 8 vocal FX, 2 arrangements; `song-agent/parity-tempo-source-b74d608`, original source stems | Actual integrated pipeline and ordinary standalone CLI on the same prepared clock. Exact parity, ground-truth accuracy, and physical violation counts. |
| alias-equivalence | 19 canonical and alias labels from the transcription map and stem bundle docs; `accuracy-suite/alias-fixture` | Run normal Studio CLI with one hash-pinned two-second GuitarSet excerpt and fixed companion stem, profiles and clock. Compare raw notes, harmonic evidence, source program/events, allocation, guide MIDI, score and TAB; exercise estimate-only bleed suppression and playable technique. Retain Basic Pitch via `--no-tsumugi-synth` for this historical synth alias cohort after PR #77; the heavy synth-panel area separately exercises automatic Tsumugi aliases. |

All published label caveats still apply: Slakh uses rendered MIDI, not annotated
human synth performances; the GuitarSet and Guitar-TECHS training-overlap notes
remain; fitted tone models estimate candidates, not authoritative effect settings.
The suite covers the registered product-facing benchmark evaluations, not all
historical tuning alternatives, unrelated research-only diagnostic refits, unmerged
specialist follow-ups, or archived reserved data. It does not validate new
separator outputs, new AU/VST renders, human listening, or hardware behavior.

### Extended merged coverage (#51–66)

The following adapters exercise the production path with fixed predecessor
receipts. The thresholds are the predecessor values plus the existing 1e-9
numeric floor, not new fits. All new outputs are written in the current run.
The full cohorts and score definitions are recorded in
`accuracy-suite/revision4/REPORT.md` on the SSD.

| Area | Registered replay | Coverage boundary |
| --- | --- | --- |
| structure | 84 human-annotated full recordings in Harmonix, Isophonics, RWC and SALAMI; paired boundary F (0.5 and 3 s), repetition and functional-role metrics. Two saved key-window regressions. | Current analyzer section entry vs legacy section candidates; no new source acquisition. |
| nonband-audio | 24 residual, 24 dedicated, 24 combined fixed Slakh live excerpts; raw exact/estimate counts, core matches, performed pitch classes, physical violations; bleed removals against reference attacks. | Residual off uses old 0.29/0.52/7 decoder; named routes compare with residual. No separator inference. |
| live-release | 30 GuitarSet performances by five conditions (150); 60 direct analyzer/score key-schedule replays. | Capture identical admitted pitches/onsets/confidences, score release refinement; clean, room and bleed remain negative controls. |
| guitar-technique | Strict and broader palm mute, opt-in pull-off, IDMT controls, P2 exercise and scope gates. Actual GridTranscriber and TAB score writer with the frozen note and string evidence; dedicated direct option routing also checked through AudioAnalyzer. | P2 long positives are full-only. Use fixed SHA-order 120 of 405 ordinary IDMT controls per technique to fit runtime. All positive cohorts retained. The earlier broader AG-PT split has no pinned strict-default score, so that cohort gates the written marks but not a fabricated gain. Ordinary picked scales retain their recorded false-mark count, not a precision claim. |
| synth-pitch | Opt-in ranker, guarded combined decoder, conditional register MAE, actual raw CLI mode receipts. Fresh guarded Slakh pad must abstain. | Re-infer saved source clips; historic guard diagnostics are distinguished from independent fresh confirmation. Fixed SHA-order half of each inherited Round 3 stress condition in each route (21 of 42). |
| guitar-mix | All 26 independent Guitar-TECHS mixtures; actual raw stem transcription from verified SW Fixed bundles vs the same bundle with provenance routing off. | No stem-audio modification or new separator. |
| live-separation | 24 Round 2 and 32 Round 2c fixed live excerpts; source and component hash checks; actual product blend with saved extractor output, score median 1-s SDR and whole-excerpt SI-SDR plus unchanged guitar hash. | Score the float64 blend at the predecessor stage and verify serialized float32 samples. No separator inference; not a fresh separator quality test. |
| vocal-fx / tune-separated | 72 original separated phrases; product schema-4 Tune-only calibration vs schema-3, presence, attack MAE, non-Tune parity. | No new AU render or separation; strong-correction suggestion only. |
| guitar-fx / detail | All 920 original fixed feature rows and 347 real IDMT/EGFX/Marshall rows. Re-evaluate current v2/detail models; numeric MAE, class/presence and coverage. | Primary features are supplied from frozen original feature receipts; real-recording feature extraction is current. |
| guitar-tone | 18 saved Nolly matched and seed renders plus 12 saved QC transfer captures. Re-execute search proposal/choice on recorded scalar losses; score persisted matched audio by current profile/log-mel distances. | Candidate WAVs for all 36 proposals were not retained, so candidate loss extraction from fresh audio is not gated. No plugin or hardware access. |
| synth-tone / round3-route | Execute actual separated matcher ranking stage on one frozen query's pair matrix with option on/off. Verify route, config, scores and winner. | Render boundary is stubbed with frozen pair rows; no plugin opened. |
| song-agent / round2 | Current section, synth-ranker/combined, vocal Tune, DSP/harmony and refined-section direct replay; saved live bundle notes/arrangement route; evidence hash seals and no-recompute resume. | Fresh Nolly/MiniFreak matcher renders and fresh separator parity explicitly ungated. Their render variation and runtime prevent a clean deterministic offline oracle. Saved tone evidence seals are gated, not fresh end-to-end matcher parity. |
| tsumugi (heavy) | Stock bias 0.0 Slakh bass (49), synth (32) and keys/organ (38); actual specialist routes vs current Basic Pitch. | Full only, explicit `--heavy`, under caller-owned `sep.lock`. Preserve raw MIDI scores; bass additionally gates octave-folded onset and offset F1 and paired gains. The raw bass zero is a label-register artifact, not evidence of model failure. |
| synth-panel (heavy, PR #77) | All 80 clean and 40 previously separated MIDI-labelled synth clips in `synth-panel`, plus five canonical/alias route checks. | Full only, explicit `--heavy`. Fresh Basic Pitch and automatic `AudioAnalyzer` Tsumugi inference on the frozen waveforms; gate onset and onset+offset precision, recall, F1, paired gains and actual worker/source/checkpoint identity. Reuse the saved separator outputs. Alias checks compare normalized source and source MIDI on one deterministically selected clean clip. |

The synth panel retains the prospective PR #77 test-only split across four render
engines, five intended patch classes and 40 patch clusters. Its ground truth is
MIDI key gates, and its separated condition uses previously saved Mega-53 synth
windows. See [the PR #77 panel protocol](../studio/research/synth-panel.md).
The Basic Pitch-only synth-duration and opt-in ranker/combined cohorts retain the
decoder and clock against which their original metrics were measured. PR #76's
recording kit supplies capture and scoring utilities; no user-confirmed new
recording labels are added to this lock.

PR #84 enforces a 36-semitone simultaneous span for a named MiniFreak setup.
The score-loss physical audit checks the same limit independently from its
allocated hand shapes. The merged-master refresh preserves all 125 PR #77
panel cases and all other existing metric eligibility. Exactly 43 score-loss
and synth-duration fast/full floors change (31 increases, 12 reviewed
decreases). The fresh 540 score-loss decision files and 64 synth-duration
guide MIDI files reproduce the approved candidate byte-for-byte, with 215
illegal cells and 16 illegal sounding timestamps reduced to zero. The
remaining 21 areas are unchanged. PR #80's declared meter/swing and PR #82's
fresh live beat tracker have their own benchmarks; the registered suite
retains its existing uniform/saved clocks. PR #83 updates song evidence.
See the complete floor reconciliation and corrected fast lead sustain
explanations in `accuracy-suite/revision5/pr84-reviewed-adoption/PR84-CHANGES.md`.

PR #86 further requires all sounding notes of the named MiniFreak to fit a
37-key C-to-C keybed at an allowed octave position. The independent
score-loss physical audit also checks that condition. The full refresh
reproduced the 47 reviewed aggregate changes (23 fast and 24 full) with
26 increases and 21 decreases relative to the adopted PR #84 floors.
The cumulative 47 changes relative to the pre-PR #84 lock comprise 28
increases and 19 decreases. Eligibility and the other 21 area floor maps
are unchanged. In the fresh decision and guide outputs, illegal grid cells
fell from 357 to zero and illegal sounding MIDI positions from 107 to zero.
The exact three-way floor reconciliation, affected cases, source PRs and
causes are recorded in
`accuracy-suite/revision5/pr86-reviewed-adoption/PR86-CHANGES.md`.
PR #85's keyboard geometry and export changes do not alter the other
registered metric values.

PR #67 intentionally restored the global key outside regional key windows. The
structure auto key-window and 14 of 60 live-release key schedules have reviewed
successor receipts; DSP and the other 46 schedules are unchanged. Both historical
receipts and successors are hash-pinned. The refresh report lists every changed
schedule under `receipt_successors`; the adapter checks independently that only
the documented global-fallback schedule and its score key signatures changed.
The live replay also checks the original ensemble chord evidence. PR #74
subsequently merges enharmonic estimated key regions into one printed
signature; all 60 schedules were reprojected and eight changed, with the
same global/regional evidence and unchanged structure window fixtures.
Both prior successor receipts and the newly reviewed successor are pinned.

PR #71 changed the default bass decoder to 0.47/0.70/10 with octave
collapse. The old 49-stem Slakh bass cohort now gates octave-folded
precision, recall and F1 for onset and offset. The raw-label metrics
are retained for historical inventory and diagnostic comparison, not
interpreted as the sounding-pitch accuracy of the new decoder. The
folded expectations are reconstructed from the original hash-pinned
activations using PR #71's independent fixed candidate; 45 of 49 also
exactly reproduce the PR #71 verified sounding-register predecessor.
The remaining four retain folded scoring rather than a guessed octave.
The saved song-agent live bundle bass note count successor is independently
projected on the same source (21 → 8), so its count equality gate is not
lowered. Tsumugi's on arm is unchanged; its paired gain is measured against
the improved default and may legitimately decrease.

The Slakh bass samples generally sound an octave below written MIDI labels.
The bass stock raw Tsumugi onset/offset F1 remains zero on those labels, while
the octave-folded gate preserves exact pitch-class and onset/offset timing
(50 ms, 50 cents, release max 50 ms or 20% of duration). It folds both arms
and labels modulo 12 without fitting a register shift to predictions, so a
missing or wrong-note specialist output fails accuracy even if routing is
correct. It does not establish octave accuracy.

Adaptive MiniFreak matching, Mantra harmony, and keyboard-layer sharing opt-ins (#69/#70/#73), fresh PR #68 guitar tone matching, novel separation
outputs, matched plugin state generation, and real-world listening/hardware are not
gated. #57 label/alias equivalence remains directly covered by the prior alias area.

The extra fast selection also respects SHA order, not measured performance. The
section area uses one per corpus, residual uses three (the original frozen ablation
already contains a removal), release uses three per condition, technique uses one per
shorter positive cohort and two ordinary controls, synth pitch uses one per selected
cohort, guitar tone uses one per saved-render domain. The named-family routes,
key-window/key-schedule replays, long P2 scores and ordinary exercise controls are
full-only. The report records runtime-driven reductions and observed paired intervals.

The original verified 78cdb90 branch ran all 13 areas in fast mode in 262 seconds
(307 grouped cases; 36.5 seconds for the alias guard). The original 12-area
fast run took 1,375 seconds under concurrent memory pressure. Its full-mode
validation covered 3,394 grouped cases across separate invocations, with
7,320 seconds of accumulated evaluator time under shared load. Each grouped
synth-ranking case can contain many individually identified queries.
See `accuracy-suite/VERIFICATION.json` on the SSD for those original receipts.
The first current-master refresh on 9434f52 plus the independently reviewed
alias fix (later merged in #57) measured 3,406 full grouped cases in 3,051 seconds.
Fast mode now includes 311 case IDs. See `accuracy-suite/revision2/REPORT.md`
and the refresh run's `baseline-changes.json` for the current measurements,
data hashes, independent false-pass reproductions, and test logs.

The final refresh on master `8dc32be` (#63) measured the same 3,406 full
groups in 1,756 seconds. No previously adopted item value, scoring eligibility,
aggregate value/count, inventory hash, model hash or noise tolerance changed.
After adoption, all 311 fast cases passed in 187 seconds and all 3,406 full
cases passed in 1,230 seconds. The independent full replay exactly reproduced
42,493 finite item metric values and 317 undefined slots. See
`accuracy-suite/revision3/REPORT.md` and `VERIFICATION.json` there for the final
receipts and the rejected two-full-only-case eligibility-swap transaction.

### Alias guard contract

The alias fixtures use the same original audio, clock and profile per family.
Guitar covers guitar, acoustic-guitar, electric-guitar, guitars, lead-guitar and
rhythm-guitar; keys covers keys, piano, keyboard, keyboards, electric-piano,
digital-piano, organ and harpsichord; synth covers synth, synthesizer,
synthesiser, synth-lead and synth-pad.

Source IDs and base roles must remain intact. The only intentional role
distinction in this fixture is that lead-guitar and rhythm-guitar have
`base_role=harmony`, not the native guitar `pulse`. Their pitch/hold reduction,
allocation, fingering and resulting MIDI/score/TAB are compared against a
canonical guitar arrangement with only the harmony role changed.
The raw note, source MIDI, harmonic and bleed evidence must still match native
guitar exactly. Only label references, generated file paths and the optional
`Arranged from: <label>` notation cue are excluded as non-musical metadata.
The guard verifies actual string/fret-to-pitch consistency on each sounding
guitar cell and TAB note. An additional aligned estimate probe attenuates half a
second of the same stem by 0.005; genuine quiet-stem suppression must trigger
and produce the same evidence under every label. This is not a second
separator run. A one-bar fixture cannot establish a regional key; Studio's
separate alias harmony tests cover a multi-bar chord progression and local key.

## Results and gate

Every invocation creates:

```text
/Volumes/external/music/experiments/accuracy-20261203/accuracy-suite/runs/<UTC timestamp>/
  summary.json
  <area>/run.log
  <area>/result.json
  <area>/... generated benchmark artifacts and caches
```

The summary records the executing Git revision, dirty state, model hashes,
per-area exit status and wall time. Each result records the verified input
hashes, interpreter and package versions, per-case expected/actual metrics,
aggregate values, scored denominators, and explicit failures. Larger is better
for every stored metric; error measures and physical violation counts are
negated. A conditional metric cannot silently exchange comparable items: eligibility is
checked by cohort, case ID and metric before comparison, even if the aggregate count
and mean are unchanged. Presence
F1 uses pooled TP/FP/FN, not a mean of item F1; balanced recall averages the
present truth classes, then the heads. Scalar case metrics also report the
population standard deviation across the cases, separately from replay noise. Numeric
FX error uses the comparable predicted-item denominator; tolerance and joint family
accuracy use all applicable labels. Score-loss physical checks cover guitar and bass
string/fret identities, fret caps, and keyboard hand shapes.

Each metric must meet its recorded mean minus its measured replay-noise allowance
(a numeric floor of 1e-9 is used for deterministic comparisons). Dataset
item spread is **not** runtime noise. The baseline and input inventory are
independently pinned; missing cases, missing/changed files, nonfinite values,
malformed metrics, or a worker that fails to publish a result all fail the run.
An improved metric does not cancel a decreased metric in another cohort.

The [December 4 re-audit](accuracy-claims-corrections.md#pr-65) confirms this is a
one-sided floor, not exact equality for metrics: upward changes alone pass. Fast mode
uses selected cases (e.g. 9/460 primary key items); the re-audit sampled five full/fast
areas and integration verified 311 fast cases, not all full cases. The historical Slakh
synth-duration floors use #40 admission. A fast-area replay of the now-rejected pre-#40
admission candidate (three lead and three pad clips) failed 29/32 metric floors, including
lead raw onset F1 0.2653 to 0.1309 and pad raw onset F1 0.3567 to 0.2753. The independent
review replayed all 32 stems: the candidate failed 30/32 metric floors, with eight
eligibility-change and six reduced-denominator diagnostics; the shipped #40/#47 decoder
passed all full synth-duration floors. The default remains unchanged and the lock was not
refreshed. This does not imply that the whole suite was rerun on the correction branch.

The lock retains the historical PR #45 values and fully pins the refreshed
master measurements. The final 8dc32be refresh retains the 9434f52 values:
song-agent's two arrangement cases have
core F1 .394157 and non-band F1 .244625, compared with the previous
78cdb90 non-band floor .170724. Both arrangements are now in fast mode;
all 19 direct-vs-integrated comparisons remain exact with zero physical
violations. PR #54 changed the residual-other decoder, which also changes
the auto multi-stem note-based chord map. Independent raw replays on all
24 Slakh auto4 recordings establish the before/after trade-off: majmin
.771292 to .751661, sevenths .692899 to .676494, root .734309 to .713700,
segmentation .503344 to .496591. Bass and drum note/event lists remained
equal. The refreshed current values are regression targets, not an enlarged
noise band; original values and raw source receipts remain available.

Do not change the lock or replace an inventory to suppress a real regression.
If an intentional product change improves a frozen measure but loses another,
report and resolve the trade-off first. A new selected baseline needs a separate
review on the exact same labels, hashes, and settings.

## Explicit baseline refresh after a change on main

First fetch and rebase the suite branch onto the reviewed `main`. From that clean
checkout, run:

```sh
python3 -B tools/accuracy_suite.py --refresh-baseline --heavy
```

This is a deliberate full measurement, **not** an acceptance run or a way to
silence regressions. With registered heavy coverage, refresh requires `--heavy` and the active caller-owned lock. Both heavy workers run first in sorted area order; release the lock as soon as the last recorded heavy exit (`tsumugi: exit ...`) is published before ordinary areas continue. Ordinary fast/full remain lock-free.

The command captures the local `origin/main` revision and
executing suite commit; it refuses a dirty checkout or an `origin/main` not in the branch
history. It revalidates every previously frozen file, fast/full case and historical metric,
allows explicitly added cohorts/metrics and reviewed successor receipts without
removing historical files, and measures the current production path
on all full cases. It refuses broken alias equality, integration parity, and
physical artifact validity. Each area's complete result and fresh inventory are
written to a new SSD run; the previous lock, candidate lock, all changed
fast/full metric values and counts, and changed individual full-case metric
values are saved alongside the summary. Reviewed successor receipts list the
old/new hashes, reason and exact per-case diffs in `baseline-changes.json`. Eligibility is compared against the
previously adopted full receipt, not the historical prediction. Even a
full-only swap with identical counts and means is listed by case ID and
metric in `baseline-changes.json`. By default any changed eligibility
rejects the refresh and leaves the previous lock byte-identical.
After reviewing each changed case, explicitly rerun with
`--refresh-baseline --heavy --accept-eligibility-changes` to allow adoption. The summary
records the accepted changes. Aggregate value decreases in either fast or full mode
also reject adoption by default. The summary distinguishes decreased/increased
aggregate and individual values. After review, `--accept-value-decreases` is the
explicit override for aggregate decreases. The candidate aggregates are independently
recomputed from the full case receipt so stale summaries cannot hide a decrease. Only after every requested area completes and these checks pass does the command
copy the inventory and result to immutable
`accuracy-suite/baselines/<suite-source-commit-7>/<area>/`, verify each digest and
atomically replace the tracked lock. Never overwrite a conflicting permanent folder.
Historical locks referring to runs remain readable. Once no lock refers to an old
suite run, that run folder is disposable; baselines are permanent. Existing noise
tolerances cannot widen. Newly covered deterministic endpoints use the same
1e-9 floor; no population spread is treated as noise.

Review `baseline-changes.json` before committing the refreshed lock. A measured
chord trade-off caused by a merged upstream note/filter change must be reviewed,
not hidden by a stale decoder-only replay. Gains such as non-band arrangement
coverage become new floors. Run the default command against the refreshed lock,
then deliberately inject regressions. Ordinary fast/full/injection commands
never modify the lock. If `main` moves during measurement, the receipt still
names the exact starting revision; rebase and refresh again for the later
revision. Do not adopt results of an unreviewed product branch.

## Verify the gate

```sh
python3 -B -m unittest discover -s tools -p test_accuracy_suite.py -v
python3 -B tools/accuracy_suite.py --inject
# Under the caller-owned heavy-model lock:
python3 -B tools/accuracy_suite.py --full --heavy --area tsumugi --area synth-panel --inject
```

The second command is a deliberate failure probe, never an acceptance run.
It changes the current predictions or realization in memory (legacy guitar
thresholds, removed arranged output, abstaining global keys, legacy chord
mapping, disabled TAB optimizer, old synth spans, bypassed vocal presence,
rules-only guitar FX, old reload test, old factory ranking, and damaged
standalone song-agent key evidence, historical non-band accuracy, and 99th-fret
bass shapes with unchanged MIDI pitches). Only new run artifacts can be written.
The alias mutation drops one formerly matching raw track projection.
At audited revision `009d491`, the parent returned 1 even if an injection was missed.
The current parent distinguishes a caught regression from a missed injection or failed
worker. Inspect each area's `exit_code` and metric-failure receipt in `summary.json`.
Each selected area must publish a metric failure (exit 1); both optional heavy
probes have no fast cases. The Tsumugi probe omits the specialist route on the full
partition, and the synth-panel probe explicitly selects Basic Pitch analysis in
place of the automatic specialist. A successful mutation,
input error, or missing receipt is not proof of sensitivity.
The parent exits 1 only if every requested injection produces a metric failure receipt,
and exits 2 if any injection is missed or lacks that evidence.

For the original PR numbers see `accuracy-suite/REPORT.md`; for the measured
trade-offs and first review corrections see `accuracy-suite/revision2/REPORT.md`.
The final master refresh and adoption regression evidence is in
`accuracy-suite/revision3/REPORT.md`.
The extended suite and post-PR #77 refresh are documented in
`accuracy-suite/revision4/REPORT.md` and `accuracy-suite/revision5/REPORT.md`.
