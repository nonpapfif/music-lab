# Accuracy claim corrections (2026-12-04)

The following qualifications supersede the scope of the original accuracy-round claims.
Original measurements, the original text in PR bodies, locked baseline numbers and frozen receipts retain
their original meaning and are not rewritten. The source audits are read-only local reports under
`/Volumes/external/music/experiments/accuracy-20261203/`: `validity-audit-1/AUDIT.md`,
`validity-audit-2/AUDIT.md`, `validity-audit-2b/AUDIT.md`, `validity-audit-3/AUDIT.md`
and `integration-audit-2/AUDIT.md`. The initial validity audits checked master `009d491`;
the completed tone audit (2b) replayed master `3406099`. Each used its own findings/probe files.
The independent follow-up `claims-correction/review/REVIEW.md` also compared the complete
32-stem synth-duration cohort with the proposed pre-#40 admission alternative.
This is a correction of evidence scope, not a new full benchmark or listening validation.


## PR #38

**Source:** `validity-audit-3/AUDIT.md`.

The frozen 24-track Slakh test uses synthetic MIDI-derived labels; non-band 50 ms macro recall
37.67% → 85.27% is near the metric's 87.22% ceiling. The 1,188 unchanged core decisions compare with
the core-only candidate, not cb6621b: 176/1,188 differ from that base.

## PR #39

**Source:** `validity-audit-3/AUDIT.md`.

The 71.18% weighted macro over GTZAN, GuitarSet and GiantSteps+ includes GuitarSet's 77.0% result;
all 30 GuitarSet test songs also occur in training. The two other corpora give a 68.26% macro; GTZAN
has six within-test duplicate songs and GiantSteps+ is EDM only.

## PR #40

**Source:** `validity-audit-1/AUDIT.md`, `claims-correction/review/REVIEW.md`.

GuitarSet 0.640 → 0.797 is held out only from threshold selection: Basic Pitch trained on about 90%
of GuitarSet (exact membership unpublished; paper arXiv:2203.09893, Table 1), and 54/80 test items
share tuning lead sheets. Four new synthetic guitar clips independently improved. The Slakh guitar
gain holds; Slakh training overlap is unresolved though likely outside training by official split.
One validation/test track pair shares an underlying MSD song. Slakh synth 0.168 → 0.227 holds on 32
renders but fails to transfer: eight new synth performances score 0.838 → 0.794 onset F1 and 0.110 →
0.021 raw onset+offset F1 before PR #47. Tuning used only ten Slakh synth items with octave-label
issues. The general synth improvement claim is withdrawn; the pre-#40 admission is an evaluated
research alternative, not a restored default. With #47 release refinement in both paths, the
eight-clip macro onset/offset F1 changes 0.7938/0.3604 → 0.8413/0.3110 for the alternative.
Pooled onset/offset F1 on the same 148 notes instead falls 0.7908/0.3856 → 0.7738/0.3095;
the macro onset gain is sensitive to one clip (+0.4375). On the full 32 Slakh stems the model-note
F1 falls 0.2321/0.0678 → 0.1727/0.0366 and band-live guide F1 falls
0.1795/0.0456 → 0.1462/0.0242. Keep #40 admission and #47 release as the ordinary default.
The calibrated pitch opt-ins retain their original behavior; no alternative user-facing switch
is introduced. Neither synthetic corpus establishes accuracy on human-played synths.

## PR #41

**Source:** `validity-audit-1/AUDIT.md`.

The +0.160 GuitarSet onset F1 gain includes +0.111 from changing the grid2 default to grid4; the
rhythm-attack change adds +0.049 at grid4 (lead-sheet cluster interval +0.033 to +0.066). The
81/71/45% figures measure recall of detected attacks on development excerpts, not held-out precision
or ground truth; ZERO attack support fell 0.89 → 0.59. GuitarSet likely overlaps Basic Pitch
training and 54/80 clips share #40 tuning lead sheets.

## PR #42

**Source:** `validity-audit-2/AUDIT.md`.

The original 151 → 90/23,688 comparison result holds, not elimination of false failures. All false
failures come from 34 variable presets (1.76% → 1.05% over their 8,568 overlapping partitions), and
five presets account for 54/61 removed failures; nine improve, one worsens, 84 tie. Preset-bootstrap
reduction interval is 18–113. Four fresh live reloads passed both rules and about 6 dB volume edits
failed both; they do not independently reproduce the false-failure reduction or establish
sensitivity to smaller edits.

## PR #43

**Source:** `validity-audit-2b/AUDIT.md`.

The PR originally mixed editions of the Mantra experiment. Use the revised high-shelf-corrected
calibration consistently: nine-effect macro-F1 0.236 → 0.685 on 168 renders of four sustained-vowel
recordings; delay MAE 58.77 → 19.80 ms (32 positives); RT60 MAE 1.509 → 0.509 s (24 positives);
and separated macro-F1 0.221 → 0.462 (25 clips, two singers), not 0.229 → 0.495. The revised
eight-clip listening-model comparison is 0.163 versus analyzer 0.385, not 0.607; one exemplar
changed and the model answered 55/72 questions. This is a replay of saved model answers,
not human listening. The singer and audio split holds, but settings repeat across tune and test,
including all harmony challenge recipes. The 31/64 → 55/64 and 15/32 → 27/32 harmony joint counts
support transfer to new voices at those settings, not novel recipes. The Major-mode regression
remains material.

## PR #45

**Source:** `validity-audit-3/AUDIT.md`.

The 19/19 parity result measures equality to standalone component CLIs, not accuracy of the analysis
or draft. The component caveats apply to agent outputs. The re-audit did not rerun the full song or
determine whether canonical song notes reached the synthesis context.

## PR #46

**Source:** `validity-audit-1/AUDIT.md`.

The 70 Slakh test stems had been evaluated in earlier rounds and motivated this work; the final
freeze document postdated the run. Keys F1 0.420 → 0.577 is mainly recall (0.393 → 0.676; precision
0.511 → 0.530). Chord Jaccard covers matched chord groups only (29/38 items; final 0.873, 0.870
pre-fix), not missed chords. Synth median gain is +0.002 with 12/32 unchanged; the mixed benchmark
reuses test-track passages and authored MIDI, not independent confirmation.

## PR #47

**Source:** `validity-audit-1/AUDIT.md`, `claims-correction/review/REVIEW.md`.

The same 32 Slakh test stems were already used in #40 and score-loss rounds; no test-set parameter
selection was shown. Final band-live offset gain is 17/910 additional correct notes (13 up, 6 down;
sign-test p=0.17; interval crosses zero without the best item); six-piece adds 21 (p=0.04).
Raw-stage offset and every duration MAE and sustain-IoU interval include zero. The historical
results and retained default use #40 admission plus #47 release refinement. In the later review,
keeping #47 but substituting pre-#40 admission reduced full 32-stem band-live guide
onset/offset F1 from 0.1795/0.0456 to 0.1462/0.0242. The rejected alternative improves
the small-panel macro onset comparisons, not pooled onset or the broader Slakh guide.

## PR #48

**Source:** `validity-audit-1/AUDIT.md`.

The 12 P3 Guitar-TECHS DI clips are from one player; eight improve, one ties, three decline and the
six-piece t-interval crosses zero. Conditional string/fret accuracy is measured only on the 44.8% of
reference notes with matched pitch/onset; full TAB F1 0.181 → 0.241. Six-piece chord-span errors
rise 0.38 → 1.30. EGSet12 song 10 informed the open-position guard: the other 11 songs score 51.39%
→ 72.56%, not the full set as independent validation.

## PR #49

**Source:** `validity-audit-3/AUDIT.md`.

The GuitarSet 32.31% → 42.64% majmin and associated sevenths result is from retrospective refits on
three transposition-normalized progression folds (+1.0, +10.7, +18.8 pp majmin), not unseen-song
evidence for the shipped weights. All player-split songs overlap training. On the player split,
oracle majority-chord majmin is 36.20% versus candidate 43.40%; constant tonic major root is 38.89%
versus master 28.53%. DSP multi-stem evidence uses MIDI-derived chord labels on 24 Slakh tracks.

## PR #50

**Source:** `validity-audit-2/AUDIT.md`.

Report the 72-preset/216-query result as historical: the paired recompute ties top-1 at 173/216 (11
gains, 11 losses), though another saved-column probe gives 177 for shared and is unresolved. Top-5
195 → 197 is indistinguishable from no change (95% interval −3.2 to +5.1 pp), as is seed MAE 0.2084
→ 0.1986 (delta interval −0.024 to +0.002). Queries cluster by source/preset; patch disjointness was
not rechecked. The default-change gate failed.

## PR #51

**Source:** `validity-audit-2/AUDIT.md`.

Train/tune/test audio file, hash, path and dry-key disjointness were verified, not performer
disjointness. Five of 33 IDMT category/setting codes recur across train/tune and 45 of 100 EGFxSet
string/fret positions recur across the initial/conservative tests on different pickups. These are
shared settings/positions, not audio leakage. Headline gains and margin chronology were not
re-audited.

## PR #52

**Source:** `validity-audit-1/AUDIT.md`.

The 42 new MiniFreak patches all play the same five-note phrase used for all 18 tuning clips, so
this is patch-, not performance-disjoint. Clean onset F1 0.2484 → 0.3244 mostly removes false notes:
correct 77 → 80 of 210, outputs 456 → 300. Register MAE is conditional on pitch-class matches;
deleting errors can lower it and three clips have no register value. The opt-in retains its original
calibrated admission seed.

## PR #53

**Source:** `validity-audit-3/AUDIT.md`.

The 84-song structure results reproduce, but master is weak: a fixed 10 s grid gives boundary F3
0.357 (master 0.269), and a single segment gives pairwise F 0.474 (master 0.468). Against these
trivia the candidate improves about +0.24 and +0.12 respectively. Role accuracy 0.443 compares with
a constant chorus at 0.326; Isophonics artists may overlap tune/test.

## PR #54

**Source:** `validity-audit-3/AUDIT.md`.

The benchmark exercises actual model-separated mixed audio, but it is synthetic Slakh
virtual-instrument rendering with simulated live conditions, not human performance or real concert
audio; no actual backing vocals were tested. The 8/24 metadata-based split was checked; F1 gains and
alias counts were not re-run in this re-audit.

## PR #58

**Source:** `validity-audit-1/AUDIT.md`.

The 30 GuitarSet acoustic clips are augmented with fixed-seed synthetic stationary noise (same
crowd/IR seeds in tune and test), not actual live recordings. Composite 22.00% → 38.36% and crowd
21.95% → 40.72% hold on those clips; room-only changes none. New-seed stationary noise triggers the
guard, but clap-like bursts and speech babble trigger 0/6 and give no change. Noisy crowd
performance exceeds clean master: this fixes generally short releases when the noise gate fires, not
proven live-noise robustness. The final guard followed inspection of test/clean scores; Basic Pitch
likely trained on most GuitarSet audio. A style-cluster t-interval remains positive (+5.43 to +27.28
pp).

## PR #59

**Source:** `validity-audit-3/AUDIT.md`.

The primary 24 Slakh synthetic live-like tracks gain +0.59 dB simplified per-second median SNR
(reported as SDR, not museval BSS-eval; silent chunks skipped), and median paired SI-SDR +1.56 dB.
Nine near-silent default SW estimates dominate the +6.61 dB mean SI-SDR; on the remaining 15 tracks
gains are +0.38 dB SDR and +0.68 dB SI-SDR. An all-zero estimate can score 0 dB under the chunk
metric. Real concert stems and checkpoint training membership remain unresolved.

## PR #60

**Source:** `validity-audit-1/AUDIT.md`.

The 118-item confirmation is not content-independent: 36 Surge/Dexed renders share the tuning
generator (59% of the gain); 40 MiniFreak clips reuse the tuning phrase and correct notes fall 93 →
92. Slakh loses 103 correct notes; lead/pad F1 is 0.144 → 0.147. Most gains reflect deleted notes.
Common-reference register MAE delta interval crosses zero (−0.492 to +0.025). The 14 separated
slices reuse earlier test items, and the human-MIDI bass is sequenced MIDI rendered by plugins, not
human playing. The opt-in retains its original calibrated admission/release seed even when the guard
abstains.

## PR #62

**Source:** `validity-audit-2/AUDIT.md`.

The singer, source, audio and label disjointness holds. The 72 separated test clips represent eight
singers, just 16 Tune positives (two/singer) and 56 negatives; 5 TP / 0 FP / 11 FN means recall 5/16
(31%). Zero false positives applies only to these negatives, not the already documented vocadito_2
false fires. Attack MAE and exact schema-3 parity were not rerun here.

## PR #63

**Source:** `validity-audit-1/AUDIT.md`.

The 0.444 → 0.671 50 ms onset F1 is partly a tolerance-edge effect: new onsets move ~10 ms later,
while old onsets average ~42 ms early against test MIDI. Given Guitar-TECHS' stated up-to-100 ms
timing error, 100 ms gain is +0.057 (+0.016 to +0.093; 22/26 improve). P3 music gains ~+0.054 to
+0.082 across checks. A clean guitar comparison shows 0.461 → 0.733, so the effect is not
mix-specific; the backings exclude other harmonic instruments, and harder Slakh mixes gain +0.055
with 5/24 worse. EGSet12 tuning and P3 may share a performer (unproven). Human-focused is a second
setting on the same 26 items.

## PR #64

**Source:** `validity-audit-3/AUDIT.md`, `integration-audit-2/AUDIT.md`.

Parity is standalone equality, not correctness; component caveats carry over. Full fresh studio/live
separation was not rerun in the second integration audit. On audited revision `009d491`,
schema 4 passed via --vocal-calibration also enabled Tune despite the flag convention.
The evaluation CLI created the output folder before checking --replay-run; a bad replay
required a fresh destination. These are historical observations; see the
[current song-agent usage](song-agent.md) for calibration and replay validation.

## PR #65

**Source:** `validity-audit-3/AUDIT.md`, `integration-audit-2/AUDIT.md`,
`claims-correction/review/REVIEW.md`.

The frozen regression gate is one-sided (drops beyond the replay-noise allowance, typically 1e-9,
fail); upward changes alone do not fail. Fast mode is not the whole cohort (e.g. 9/460 primary key
items); #53 section accuracy and #54 bleed gate remain ungated. Five sampled areas and the 311-case
fast suite passed on 009d491, not a new full-suite revalidation. At that revision --inject
returned 1 even when an injection was missed. See the [current gate](accuracy-suite.md#verify-the-gate)
for exit codes and receipts. The rejected pre-#40 admission
candidate failed 29/32 historical floors in the six-case Slakh synth-duration fast selection
and 30/32 metric floors on the full 32 stems; the reviewer also found eligibility and denominator
changes. The shipped #40/#47 path passed every full synth-duration floor. No lock refresh was
made and the default stays unchanged.

## PR #66

**Source:** `validity-audit-1/AUDIT.md`, `integration-audit-2/AUDIT.md`.

The 0.794/0.360 Basic Pitch isolated synth comparator uses the retained #40 admission plus #47
release. Pre-#40 admission alone scores 0.838 macro onset; the research alternative with #47
release scores 0.841/0.311 but loses pooled onset and full Slakh guide accuracy (see #40).
The Tsumugi 0.982/0.946 receipt is historical, not re-inferred. New GM SoundFont pieces are
content-new but close to Tsumugi's training-render domain. GuitarSet overlap is Basic Pitch
training, not Lakh; Slakh Lakh overlap is uncertain. On audited revision `009d491`, a verified
SW bundle with --tsumugi-guitar could keep guitar_from_mix=true despite not using the Basic
Pitch verified decoder. Conflict validation/exit codes differed (argparse 2 vs service 1);
missing required stems could leave a failed session. See [current Studio usage](../studio/usage.md)
for decoder provenance and option validation. The song agent does not request Tsumugi.

## PR #67

**Source:** `validity-audit-3/AUDIT.md`, `integration-audit-2/AUDIT.md`.

Printed key-signature fixes do not validate global key estimates. Slakh 1,992-row parity and organ
146/165 were not re-run here; retained synth-pad/digital-piano cover behavior is deliberate.
Synth-lead also lacks native synth allocation fit. At audited revision `009d491`,
programmatic AnalysisOptions defaulted steps_per_beat to 2 while the CLI defaulted to 4, so
default-option reanalysis could reset 4 to 2; named strings/brass did not feed harmony. See the
[current Studio usage](../studio/usage.md) for the grid and harmony fixes.

## PR #68

**Source:** `integration-audit-2/AUDIT.md`, `validity-audit-2b/AUDIT.md`.

At audited revision `009d491`, the documented valid QC sheet route worked, but --qc-sheet
was checked only after search and four WAV writes. A bad path or missing block exited 1 with
no match.json, and a retry needed a fresh folder. The old build-cabs 5/3 default gave a grid
that failed the 1 dB validation (1.35 dB); other invalid inputs could traceback and nonpositive
steps were unchecked. See the [current Tone usage](../tone/README.md#multi-family-guitar-tone-matching-experimental-opt-in)
for preflight and grid defaults. Profile-distance evidence is not dial recovery or QC hardware parity.

The completed tone audit reproduced the fixed H1 profile improvement 0.183214 → 0.128232.
The six actual separated H1 references improve from 0.163643 to 0.134127 (lower is better;
five of six improve), evaluated against their clean counterparts. The PR's 0.244 → 0.195
is incorrectly labeled as separated: it is the H2 result, 0.243894 → 0.194459 on 14 clean
extended-family plugin renders. Log-mel is a secondary spectral metric withheld from search
and selection, not independent listening evidence. H1 reuses #55 references and results.
The H1 same-probe truth-render distance worsens 0.196868 → 0.213397; the QC 24 rows are two
input-level treatments of the same 12 captures. No perceptual or hardware-chain improvement
is established.


## Unresolved verification

Validity audit 2 was partial. The completed `validity-audit-2b/AUDIT.md` re-audited
#43, #44, #51, #55, #62 and #68. It verified the named #44, #51, #55 and #62 headlines
with the scope and split limitations documented there; the #43 and #68 corrections above
use its revised evidence. Its product and metric replays do not establish human listening
quality, unseen effect recipes or QC hardware equivalence. No new separation or
heavy-model run is implied.
