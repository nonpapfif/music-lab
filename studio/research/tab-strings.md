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
