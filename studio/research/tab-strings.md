# Guitar TAB string/fret benchmark

Studio keeps the existing note transcription, playable note allocation, source coverage, and
ties. After physical admission, dynamic programming enumerates legal guitar string/fret
shapes and chooses a path across contiguous bars for each physical guitar setup. Covered
multi-source shapes are pinned, and retained holds must stay on the same string and fret.
Where there is no feasible new path, the admitted shape path is preserved. The Telecaster
keeps its 21-fret maximum; generic 24-fret setups retain their reach.

The local chord-shape cost was fitted from annotated GuitarSet tuning players 00 and 01.
It models total fret height, open strings, positive-fret span, internal string gaps, and
pitch-order string crossings. The temporal cost penalizes nearby hand shifts and single-note
string jumps. In model-assisted analysis only, the optional pinned CPU TabCNN supplies
string-specific timbre evidence projected onto the existing pitch cells. It cannot add or
remove a pitch. Weak or unavailable scores do not force a position. The model supports frets
0–19; higher positions remain available to the score-only constraints. Without usable audio evidence, DSP-only and saved
older analysis preserve the original admitted fingering. A strongly open-position passage
also keeps its admitted shapes when the audio model disagrees. Re-analyze a source with the installed local
checkpoint to obtain audio evidence. Edited cells ignore their old scores.

## Reproduce

Run from `studio/` in the existing Studio environment. Use the experiment SSD, not Git,
for all datasets and outputs.

```sh
E=/Volumes/external/music/experiments/accuracy-20261203
export MCOPY_ASSETS_ROOT="$HOME/Music/music-lab/studio"
P="$MCOPY_ASSETS_ROOT/.venv/bin/python"
export NUMBA_CACHE_DIR="$E/tab-strings/cache/numba"
export PYTHONDONTWRITEBYTECODE=1
"$P" -m research.score_loss_ground_truth \
  --manifest "$E/transcription-gt/guitarset-manifest.json" \
  --output "$E/tab-strings/new-tune-source" --split tune --steps-per-beat 4
"$P" -m research.tab_strings --round-root "$E" \
  --output "$E/tab-strings/new-tune" --split tune \
  --tune-source "$E/tab-strings/new-tune-source"
"$P" -m research.tab_strings --round-root "$E" \
  --output "$E/tab-strings/new-test" --split test \
  --tune-source "$E/tab-strings/new-tune-source"
```

The evaluation reuses the existing 120-recording GuitarSet manifest, cached TabCNN frame
probabilities and decoded notes, and held-out grid4 Studio source analysis from the score-loss
review. It verifies source and label hashes, model identity and source coordinate range. The
tuning and test groups are disjoint by performer: 40 recordings from players 00/01, 80 from
02–05. No locally held-out recording was used to fit the shape prior or select its weights.
However, the pinned GuitarProFX checkpoint was trained on GuitarSet (five of six players)
plus synthetic GuitarProFX; the GuitarSet comparison is training-overlapping, not independent
model validation. Exact fold identity is unverified. Independent electric-guitar comparisons
are documented in the external report.

Three complementary conditions: isolated 50 ms ground-truth attack groups (unquantized pitches,
no held-tail modeling), ground-truth notes mapped onto the same Studio grid, and the actual
model-transcribed Studio arrangement. The last two use both shipped profiles. One-to-one
exact integer MIDI pitch and inclusive 50 ms onset matching does not use the string labels.
Exact string/fret and fret errors are conditional on those pairs; recall and F1 count missing
and spurious notes. The offset variant requires max(50 ms, 20% reference duration) tolerance.
Physical audit covers string collisions, spans over five positive frets, four-finger and
fret-cap violations, and tie movement. Paired recording bootstrap stratifies by performer,
and a four-player cluster bootstrap is a sensitivity check. See the external
`tab-strings/REPORT.md` for per-item receipts and conclusions.

GuitarSet is a human acoustic-guitar corpus with string annotations, not a separated electric
guitar performance. Model evidence and these fret/hand constraints do not verify actual
fingering comfort or listening quality. No hardware test is implied.


## Independent electric-guitar replay

The shipped checkpoint is GuitarProFX (DAFx 2024), not the later Guitar-TECHS-augmented
TabCNN model. The [published training method](https://www.dafx.de/paper-archive/2024/papers/DAFx24_paper_99.pdf)
lists GuitarSet and synthetic DadaGP performance tracks using recorded tones. The
[Guitar-TECHS release](https://zenodo.org/records/14963133) (CC BY 4.0) contains
separate real performances. The evaluation preserves the original audio, string-number
MIDI/JAMS labels, and the same 50 ms matching rule; labels outside standard-tuning
0–24 fret range are counted as excluded. The P3 direct-input music archive is the
primary new independent collection. The predetermined P1/P2 scale/chord mirror
subset contributes a separate structured-material check. The underlying
Guitar-TECHS paper notes that the MIDI clock may differ from audio by up to 100 ms.
No clock alignment was optimized using scoring labels. Some excerpts use a capo;
pitch-derived frets describe standard-tuning absolute position, not independently
video-confirmed fingers.

From Studio, use the saved external assets and manifest. The old EGSet12 sources
are read only. New source analysis runs into a fresh output path.

```sh
E=/Volumes/external/music/experiments/accuracy-20261203/tab-strings
export MCOPY_ASSETS_ROOT="$HOME/Music/music-lab/studio"
P="$MCOPY_ASSETS_ROOT/.venv/bin/python"
"$P" -m research.tab_strings_independent --root "$E/independent" \
  --review "$E/review" --manifest "$E/independent/manifest.json" \
  --output "$E/independent/new-grid4" --workers 2
```

The actual EGSet12 song 10 regression is asserted in this runner (both profiles'
60/60 matching pitch attacks retain exact TAB at grid4). The unit fixture also
covers repeated open G/B with contradictory audio and long legacy score-only
passages. The external report records the real CLI and saved-session rerender
checks and separate independent paired intervals. Treat the old GuitarSet scores
as training-overlapping historical diagnostics, not independent claims.

**Correction (2026-12-04; [#48](../../docs/accuracy-claims-corrections.md#pr-48),
[#40](../../docs/accuracy-claims-corrections.md#pr-40)).** The 12 P3 recordings are one performer (8
improve, 3 decline, 1 tie). Conditional exact string/fret 39.45% to 54.52% covers only the 44.8% of
correctly matched pitch/onset reference notes; full TAB F1 is 0.181 to 0.241. The six-piece
t-interval crosses zero and chord-span errors rise 0.38 to 1.30. EGSet12 song 10 informed the guard;
the other 11 songs score 51.39% to 72.56%. Basic Pitch likely trained on most GuitarSet items too.

## Comfort audit and noninferiority experiment

The opt-in research runner audits the saved rehearsal decision ledgers and their printed
guitar TABs, then compares a tie-aware comfort refinement with current default allocation
on the same frozen Guitar-TECHS and EGSet12 source analysis. It writes candidate MusicXML,
per-player/per-bar CSVs, matched-note scores, and bootstrap summaries to a new experiment
directory. It does not re-transcribe audio, alter prior packages, or load a model.

```sh
E=/Volumes/external/music/experiments/accuracy-20261203/guitar-grips
export MCOPY_ASSETS_ROOT="$HOME/Music/music-lab/studio"
"$MCOPY_ASSETS_ROOT/.venv/bin/python" -m research.guitar_grips \
  --frozen "$E/frozen-inputs.json" --split test --output "$E/replay-test"
```

Run from Studio with an unused output directory. The frozen gate, selection and report live
in `$E/FROZEN.md` and `$E/REPORT.md`. In the six real-song test packages, wide sounding
cells decreased from 828 to 634 (23.4%; required 25%). EGSet12 six-piece mean full TAB F1
decreased from 0.537 to 0.522, and multiple conditional string/fret noninferiority gates
failed. The candidate is **research only**; the default allocator has not changed.
The source analyzer does not label distortion, and the rhythm/voicing proxy is not an
actual tone classification. No tested recording triggered the guarded octave-note omission.
The candidate scores and geometry are not a guitarist's listening or comfort validation.
