# Bass TAB string/fret and bass transcription benchmark

Studio keeps the allocated bass pitches, ties and allocation. After physical admission,
`arrangement.bass_fingering` runs an exact Viterbi over legal four-string standard-tuning
shapes (E1 A1 D2 G2) for each contiguous run of a bass setup. The local cost adds 0.05 per
fret and 1.0 per open string. Moving the lowest fretted position by more than three frets
(one finger per fret) costs 0.2 per extra fret. A rest scales the move cost down as for guitar.
Held notes must keep their string and fret. The weights were selected on six IDMT tune
recordings only (768-point grid).

## Data and splits

- IDMT-SMT-BASS-SINGLE-TRACKS (Fraunhofer IDMT, Zenodo): 17 human electric bass lines with
  onset, offset, pitch, string and fret. IDMT `stringNumber` 1 is the low E; Studio uses
  1 = G ... 4 = low E. Split with `random.Random(20261204)`: tune 005 007 008 011 015 017,
  test the other eleven. TAB metrics drop natural harmonics (pitch differs from open string
  plus fret; 24 notes in tune item 017). Transcription metrics keep every note at its sounding pitch.
- Slakh2100 bass with labels moved to the sounding register per stem. A stem is shifted only
  when YIN periodicity and a harmonic-contrast spectrum agree on at least 70 % of at least five
  isolated notes. Unverified stems are excluded. The old transcription-gt cohort (16 tune / 49
  test) is reused, plus 40 fresh official-train songs (tune) and 60 fresh official-test songs
  (primary held-out test).

## Reproduce

Run from `studio/` with the existing Studio interpreter. Keep datasets and outputs on the SSD.

```sh
E=/Volumes/external/music/experiments/accuracy-20261203/bass-tab
I=$E/datasets/extracted/idmt-bass-single-track
export MCOPY_ASSETS_ROOT="$HOME/Projects/music/music-lab/studio"
P="$MCOPY_ASSETS_ROOT/.venv/bin/python"
$P -m research.bass_tab tune --idmt "$I" --output "$E/tab" --split tune
$P -m research.bass_tab oracle --idmt "$I" --output "$E/tab" --split test
$P -m research.bass_tab studio --idmt "$I" --output "$E/tab/studio" --split test
M=$E/datasets/slakh-bass/manifest.json
$P -m research.bass_transcription infer basic --manifest "$M" --idmt "$I" --runs "$E/runs"
$P -m research.bass_transcription infer tsumugi --manifest "$M" --idmt "$I" --runs "$E/runs"
PYTHONPATH="$E/../transcription-gt/metric-env/lib/python3.12/site-packages:$PWD" \
  $P -m research.bass_transcription score --manifest "$M" --idmt "$I" --runs "$E/runs" \
  --output "$E/transcription-score.json"
```

`studio` analyzes each recording as a supplied bass stem (grid4) and arranges it with the
profile. It scores the realized bass attacks from audio, and separately with annotated pitches
placed on the same Studio grid. It asserts that the allocation without TAB fields is unchanged.
Matching is one-to-one by pitch and onset within 50 ms. Conditional exact accuracy counts
string and fret on matched notes. TAB F1 is 2 × exact / (reference + estimate). Paired
intervals use a 4000-sample item bootstrap with seed 20261204.

## Results (IDMT test, 11 recordings)

| Condition | Master | Bass path | Paired delta [95 % CI] | Better/same/worse |
|---|---:|---:|---:|---:|
| Annotated notes, direct | 0.665 | 0.863 | +0.199 [+0.083, +0.327] | 8/2/1 |
| Annotated notes on Studio grid | 0.658 | 0.863 | +0.205 [+0.089, +0.334] | 8/2/1 |
| Studio from audio, conditional exact | 0.577 | 0.716 | +0.140 [+0.005, +0.281] | 7/2/2 |
| Studio from audio, TAB F1 | 0.290 | 0.365 | +0.075 [+0.006, +0.147] | 7/2/2 |

With the bass Basic Pitch decoder below, Studio TAB F1 from audio rises from 0.290 to 0.579
(+0.289 [+0.195, +0.384], 11/0/0), and conditional exact from 0.576 to 0.858.

## Transcription results (held-out, sounding register, onset F1)

Master Basic Pitch bass uses 0.29/0.52/7. The branch uses 0.47/0.70/10 with octave collapse,
selected on 54 tune items only.

| Test cohort | Items | Master | Branch | Paired delta [95 % CI] | Tsumugi (opt-in) |
|---|---:|---:|---:|---:|---:|
| Fresh Slakh | 52 | 0.649 | 0.912 | +0.262 [+0.231, +0.293] | 0.949 |
| IDMT human | 11 | 0.404 | 0.742 | +0.338 [+0.245, +0.420] | 0.941 |
| FiloBass human jazz | 48 | 0.587 | 0.757 | +0.170 [+0.137, +0.203] | not run |

Tsumugi bass was not a frozen candidate and remains opt-in.

Band-live and six-piece give identical results because the bass setup is the same. No string
collisions or held-note violations occurred. Audio TAB F1 is limited by note transcription
(pitch F1 0.507 with master Basic Pitch). The full report is `REPORT.md` in the experiment
folder.

## Limits

One player and one instrument recorded IDMT; low positions dominate. The policy has no audio
string evidence, so it cannot tell two equally plausible positions apart by timbre. Five-string
and alternate tunings are not supported.
