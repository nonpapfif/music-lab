# Studio

Prepare a recording and its timeline, inspect aligned stems, estimate notes, and turn the
reviewed evidence into playable band parts, scores, practice audio, and performance cues.
Run these commands from `studio/`. Use Python 3.11 or later with uv. The Mac setup below uses
Python 3.12 and FFmpeg. Use Python 3.12 on Apple Silicon for the optional separation runtime.

## Set up and run

Studio uses its own `.venv`; the local Music Copy and MSST interpreters are under
`environments/`. Keep them separate when running `uv sync` or `uv run`.
See [Studio setup](usage.md#start-the-studio).

```sh
uv sync --locked --python 3.12 --extra pdf
uv run --locked --no-dev python -m studio run reference.wav runs --backend dsp
```

This setup includes development and PDF dependencies. A runtime-only sync with
`--no-dev` removes development packages, and omitting `--extra pdf` removes PDF packages
from the same environment. To keep a separate runtime-only environment, set
`UV_PROJECT_ENVIRONMENT` to a different path before syncing or running it.

Pass the library directory as the second argument to `studio run` to create a new session there.
New sessions use four grid steps per beat by default in both the CLI and Studio service.
Reanalysis retains the effective saved grid unless a new value is explicitly selected;
an active prepared clock takes precedence over older contradictory session metadata.
For direct acoustic analysis and experiment compatibility, the lower-level default remains two.

### Declared meter changes and swing

The existing uniform grid remains the default. Use a JSON meter map to override it when a
reference score or musician supplies the meter or swing. For example:

```json
{
  "changes": [
    {"measure": 113, "beats": 7},
    {"measure": 120, "beats": 8},
    {"measure": 121, "beats": 4}
  ],
  "swing": 0.6666666666666666
}
```

```sh
uv run --locked --no-dev python -m studio run recording.flac runs \
  --backend dsp --bpm 124 --first-downbeat 0.756 --meter-map meter-map.json
uv run --locked --no-dev python -m recording_timeline runs/prepared \
  --title Example --input recording.flac --bpm 124 --first-downbeat 0.756 \
  --steps-per-beat 4 --meter-map meter-map.json
```

The declarations above illustrate the repeat-unfolded meter schedule of Lion on the Shore.
The printed measures 9–40 are repeated before the second ending, adding 32 measures
to the later printed meter changes at m.81, 88 and 89. The 124 BPM / 0.756 s
alignment is supported by separated-stem timing evidence but remains a review candidate.

- `changes` is optional. Entries use strictly increasing, one-based musical measure numbers
  **from the first downbeat**; pickups and preroll do not consume a measure in the map.
  Unfold written repeats and alternate endings into the performed measure sequence before
  assigning numbers. Each entry supplies 1–16 quarter-note beats until the next change.
  Before the first entry,
  `--meter` (4 by default) applies. Only quarter-note denominator meters are supported.
- `beat_times` is an optional complete, strictly increasing list of quarter-note beat
  starts in retained/prepared audio seconds, beginning at the first downbeat. Do not include
  the terminal audio end, which closes the last declared beat. A slowing final beat may be
  longer than the global median; to catch obviously incomplete maps, the final gap must
  not exceed twice the larger of the median and the last supplied inter-beat interval.
  This replaces the estimated beat clock, not the source audio; omitted BPM is derived
  from median beat spacing. An explicit first downbeat must agree. The declared beat clock
  also preserves score-grid MIDI ticks, including maps that specify beat times alone.
  A meter schedule without timestamps uses the existing beat tracker or supplied BPM/downbeat.
- `swing` is optional, a long-eighth fraction from 0.5 (straight) to 0.8. For 2:1 swing use
  2/3. The grid requires two or four steps per beat; the four-step grid divides each of the
  long and short eighths into two equal cells. Use two steps for an eighth-note-only score.
  The printed notes retain conventional rhythmic values and the score marks the swing ratio.
- Studio keeps the declaration in the session. In the service API,
  `AnalysisOptions(meter_map=...)` supplies or replaces it for import/reanalysis; omission
  retains the saved map and `{}` clears it. To import a prepared manifest, declare the map
  when preparing that manifest rather than supplying competing timing arguments at import.
  The prepared clock and per-bar fields are authoritative until the session is reanalyzed.
- The timeline's existing contiguous bar IDs still include any pickup/preroll. These IDs
  remain the numbers used in score parts and rehearsal cues. A one-bar pickup therefore
  places unfolded musical measure 113 at generated bar 114. Confirm the relation to the
  printed score before performing.

The bar-specific grid drives note quantization, phrase padding, arrangement, MIDI, guide audio,
MusicXML (including TAB XML), staff PDFs and TAB PDFs. Mixed-meter PDFs use extra space for long
measures. This is a **declared** meter/swing feature, not automatic meter-change or swing
recognition, and it does not make unreviewed note candidates performance-ready.

| Task | Command and details |
| --- | --- |
| Prepare the recording and timeline | `uv run --locked --no-dev python -m recording_timeline runs/example --title Example --input /path/to/mix.wav`. See [timeline setup and bundle format](docs/recording-timeline.md) for the timeline-only environment and optional extras. |
| Verify a timeline or extract aligned stems | `python -S -m stem_analysis inspect-timeline /path/to/recording/manifest.json`. See [stem bundles](docs/stem-bundles.md) for `separate`, models, and layer evidence. |
| Inspect stems or transcribe notes | `python -m audio_transcription inspect-stems /path/to/stems/manifest.json` uses the standard library. See [transcription](docs/audio-transcription.md) for the DSP and Basic Pitch commands and the results. |
| Arrange a timeline or passage | `uv run --locked --no-dev python -m studio run /path/to/manifest.json /path/to/library --backend dsp`. See [Studio usage](usage.md) for the CLI workflow, `rearrange.py`, profiles, scores, and guide audio. |
| Prepare, inspect, or resume a Music Copy run | `./mcopy run "Artist - Song" --input /path/to/mix.flac --stages source analysis`. See [Music Copy setup](docs/music-copy.md) for its separate Python, model assets, and saved runs. |
| Inspect or resume a stem plan | `uv run --locked --no-dev python -m studio separation status --plan /path/to/separation.json`. See [local separation](docs/local-separation.md) for the existing commands and runtimes. |
| Prepare or analyze a PDF score | `uv run --locked --extra pdf python -m score_pdf prepare /path/to/score.pdf --output runs/score/prepared`. See [PDF score analysis](docs/score-analysis.md) for crops, local OMR, and draft MIDI. |
| Split a band-score PDF into guitar, bass, keys and drums strips | `uv run --locked --extra pdf python -m score_pdf parts /path/to/score.pdf --output runs/score/parts`. See [Part strips](docs/score-analysis.md#part-strips). |
| Build an improvisation practice map | `uv run --locked --no-dev python -m improv build chart.json anchors.json out --stems /path/to/stems/manifest.json`. `chart.json` lists bars in performed order (`m`, `section`, `key`, `chords` as `[symbol, beat]`); `anchors.json` maps performed bars to seconds. Writes `out/map.json` (per-chord time, scale, pentatonic box, chord tones, landing note, reharmonization detours by level) and `out/backing.flac` (all stems except guitar). `python -m improv add URL --slug SLUG --title T --artist A [--root ROOT] [--version V] [--until download|stems|backing|anchors|meta|build] [--live]` turns a YouTube link plus an existing `ROOT/SLUG/chart.json` (optional `labels.json`, section to name) into a served entry `ROOT/SLUG/map-v1/`: yt-dlp download (original kept in `source/`, `audio.flac`, `source.json`), the Recording Timeline and `stem_analysis separate` commands (bs-roformer, six stems), both backings, drum-stem anchors (`anchors.json`, `sync-report.json`; `--live` for live recordings instead tracks onset beats on the mix and picks each section's downbeat by bass-stem agreement, and stays on for later runs through `sync-report.json` `method`; check it with `python -m checks.improv_live_accuracy ROOT` against `anchors.reference.json`), iTunes (jp) reference length, `song.json` and `map.json`. Every step skips when its output is newer than its inputs; `--until backing` runs without a chart. A chart bar may carry `"meter"`. Play it with `uv run --locked --no-dev python -m improv serve ROOT` and open http://127.0.0.1:8461 (local only). Every directory under ROOT (depth 3) holding `map.json` and `song.json` (`{"title","artist","version","audio"}`, `audio` = absolute path of the full mix) is a song in the picker; rescanned on each page load. Box choices go to its `boxes.json`, saved downbeat taps rebuild its `map.json`. Keep score-derived charts outside Git. Tests: `pytest tests/test_improv.py tests/test_improv_add.py tests/test_improv_live.py`. |

Guitar Comp and Played use the bundled [voicing catalog](improv/voicings.json).
Each source shape is fixed at its open key or transposed as a unit, with no frets
above 22. Entries retain source URLs; the [chords-db notice](improv/chords-db-LICENSE.txt)
applies only to that data. Rebuild an existing map to update its grips. In the
add pipeline, a newer catalog invalidates just the build stage.

Comp first matches the parsed formula, allowing only documented omissions. If no
shape fits, it keeps the largest sourced subsets with the chart bass and guide
tones. A constrained generator is the last resort. Use
`improv.theory.grip_counts(build_result)` for these three occurrence counts
(excluding N.C. and the detour bank), or `grip_source(symbol, key)` for one chord.
Played selects exact heard pitch classes first, then maximum overlap among shapes
using only the detected notes, chord tones and required bass. It never generates
a fingering. The original detected MIDI notes remain in the map for piano.

In the guitar chart, Auto and Played plan each uninterrupted phrase together;
N.C. resets the path. Auto also considers sourced inversions of unslashed chords
only when every requested pitch class sounds. It favors root bass. Played keeps
its bass and pitch-match tier, falling back to Auto only when no Played grip is
available. The planner weighs top-note motion and shared-string movement against
Position: it can reach up to two frets beyond the closest option to avoid a
large leap. The individual family buttons, single-chord reference and detour
picker keep their local ranking. Select Shell+top to stick to the chart bass.

On this Mac, local assets are in the main checkout's Git-ignored `~/Projects/music/music-lab/studio/`
directories.
Music Copy defaults to `studio/runs/music-copy`. The earlier Rearrange and Music Copy runs
are archived under `/Volumes/external/music/archive/`; use `--run-root` or `MCOPY_RUN_ROOT` to select
an existing Music Copy run root. Check recorded paths and identities before resuming.
In the main checkout, `MCOPY_ASSETS_ROOT` and `MCOPY_PYTHON` are not required. From another
worktree or checkout, run `export MCOPY_ASSETS_ROOT="$HOME/Projects/music/music-lab/studio"` to use those assets.
The Music Copy interpreter, Basic Pitch and the default Demucs cache use the same assets root.
See [audio setup](docs/audio.md) and the [local asset layout and Music Copy setup](docs/music-copy.md#runtime-and-assets).

For the five-piece band, pass `--profile band-live` to the Studio run. The allocator
reserves core parts, then covers additional source notes using available guitar,
piano or synth capacity. See the [arrangement engine](docs/arrangement-engine.md)
for its limits, source coverage cues and the offline MIDI benchmark.
To experiment with shared core keyboard layers and canonical keyboard/synth alias allocation,
copy a profile and set `"share_keyboard_layers": true` at its top level.
Pass the copied JSON path to `--profile`. No bundled profile enables it; the earlier frozen
MIDI comparison did not pass the coverage gates. Use it for review only.

For new live recording bundles, pass `--live-grid auto` to
`python -m recording_timeline` (selected automatically by the song agent for
`--kind live`). It uses the optional local CPU Beat This tracker and the
model-free live onset candidate while preserving the default studio clock.
See [live timeline setup](docs/recording-timeline-usage.md#live-recording-clock)
and [the paired beat accuracy experiment](research/live-grid.md).
Existing prepared clocks and explicit known tempo/downbeat settings are retained.

For the independent key-accuracy research harness and external results, see
[key accuracy](research/key-accuracy.md).

Full-song recording and Studio section candidates use beat-synchronous spectral
recurrence, with section role and repetition evidence for rehearsal cues. See
[section accuracy](research/structure-accuracy.md) for the annotated benchmark.

The [ground-truth transcription benchmark](research/transcription_gt/README.md) measures
raw note candidates against public annotated audio/MIDI on separate tuning and test splits.
The [recording kit evaluator](research/README.md#new-recording-kit-evaluation) scores
confirmed guitar TAB and known synth MIDI against new DI, Quad Cortex and MiniFreak
recordings. It freezes input identities, reports missing captures, and reserves the
preassigned holdout. It runs offline and leaves the production defaults unchanged.
The [non-band audio benchmark](research/nonband_audio/README.md) evaluates residual note
recovery and family attribution on the same frozen separated mixtures through band-live.
The [backing-vocal harmony benchmark](research/vocal-harmony.md) evaluates experimental
multivoice note and Mantra-setting candidates against annotated choir and AU renders.
It improved held-out clean float-pitch note F1 and interval estimates, but separated
rounded-MIDI/offset accuracy and single-stem Mantra recovery regressed.
It remains separate from the default transcription route.

`python -m acoustic.mantra_harmony LEAD BACKING OUT.json --key ROOT [--key-mode minor]` is an
opt-in Mantra harmony-candidate report for separate lead and backing vocal stems. It uses the
frozen A1 decoder and emits Mantra fields only when its confidence passes a threshold fixed on
tuning singers; otherwise it abstains. See [Mantra harmony candidates](research/vocal-harmony-2.md)
for the held-out precision and abstention rates. No default output changes.

New model-assisted Studio sessions automatically use the installed Tsumugi keyboard
worker on recognized synth stems. The prospective four-engine panel improved macro
onset/offset F1 from 0.618/0.270 to 0.772/0.570 on 80 clean clips and from
0.350/0.133 to 0.452/0.299 on 40 Mega-53 separated clips; every prespecified
class noninferiority gate passed. See the [synth default panel](research/synth-panel.md)
for the synthetic data scope and uncertainty. Ordinary keys and guitar retain Basic Pitch.
Use `--no-tsumugi-synth` to select the existing Basic Pitch synth decoder (#40
admission and #47 release). DSP, explicit decoder choices and pre-existing saved
session choices are preserved. If the optional Tsumugi assets are absent, automatic
selection retains the available Basic Pitch/DSP route; explicit Tsumugi requests
and failed workers report errors.

For an identified MiniFreak synth stem, `--synth-pitch-ranker` opts into an experimental
Basic Pitch harmonic-layer and register hypothesis selector. A research replay of
pre-#40 admission improved the eight-clip macro onset metric but regressed pooled onset
and final guide accuracy on all 32 Slakh stems in aggregate. The selector improved onset F1 on new MiniFreak patches
playing the tuning phrase, mostly by removing false notes, but not Slakh register accuracy. See [synth pitch accuracy](research/synth-pitch.md)
for the split, commands, measured limitations and review status.
The [guitar mixture benchmark](research/guitar-mix-notes.md) measures those
raw notes after default guitar separation on controlled, independently annotated
electric guitar performances.

The [live-condition benchmark](research/live-transcription.md) adds paired room, crowd,
spill and codec ablations, and replays aligned cached separator outputs.

For other synth material, `--synth-pitch-combined` selects a separate calibrated
waveform/neural timing and register combiner with clip-level abstention. The historical
118-item confirmation (reused phrases/generator) improved onset F1 (0.491 to 0.589), mostly
through deleting notes; the shared-reference register interval crosses zero. Both opt-ins
retain their original calibrated admission seed. See
[general synth pitch accuracy](research/general-synth-pitch.md) and the
[December 4 claim corrections](../docs/accuracy-claims-corrections.md).

Guitar TAB keeps the allocated pitches and ties, then selects a continuous legal string/fret
path. Model-assisted guitar analysis also saves candidate string probabilities when the local
pinned TabCNN checkpoint and its CPU runtime are available. DSP-only, older score sources,
and unsupported audio formats preserve the original admitted fingering. See
[the GuitarSet string/fret benchmark](research/tab-strings.md) for the split and reproduction.
Empty TAB projections carry explicit warnings; a dedicated guitar profile remains an explicit
alternative to a dual-role allocation. See [rehearsal geometry and edits](docs/rehearsal-geometry.md)
for the held-note keyboard and C-to-C MiniFreak screens, documented section-label corrections,
and canonical QA package publication.

Bass TAB (four-string standard tuning) keeps the allocated pitches and ties, then chooses a
string/fret path that stays within a one-finger-per-fret hand position and avoids open strings
where a fretted note is near. On held-out human IDMT bass lines, exact string+fret accuracy on
matched notes rose from 0.577 to 0.716 through the full Studio path. See
[the bass TAB benchmark](research/bass-tab.md).

On a model-assisted standalone guitar recording explicitly supplied as a guitar stem
with the same decoded samples as the reference, Studio can add strict palm-mute
cues by default. Experimental pull-off cues require explicit `--guitar-pull-off`
(default off) and two retained monophonic attacks on the same realized string,
with no intervening attack. On fresh player-disjoint Oslo
protocol windows its actual TAB F1 is 0.320 (4/4 predicted windows correct,
conditional exact precision 95% interval 39.8–100%). The audited EG-IPT DI
subset (108 clips) and paired dynamic mic transfer each give clip F1 0.400
(3/3, interval 29.2–100%). Artificial 50 ms note F1 is 0.560
(7/7, interval 59.0–100%). These do not measure human note-time or original
fingering accuracy. Independent review found 33 false pull-offs on four
Guitar-TECHS P2 alternate-picked scales (3.06/min), exceeding the 0.5/min
gate; use the option only as a review aid.

Strict default `P.M.` requires the physical damping gate and both raw-note and
measured attack clocks to agree with the written grid. Fresh recording-disjoint
AG-PT confirmation gives 16/16 correct (50 ms pitch+onset F1 0.086,
conditional exact precision 95% interval 79.4–100%); repeated electric
Guitar-TECHS P2 DI/amp each give 5/6 correct (83.33%, interval 35.9–99.6%).
Recall is low. The strict policy produced zero false marks on 405 distinct
IDMT ordinary controls (312 single-note, 88 chord, 5 musical excerpts) and
on the four P2 scales. The scoped one-sided exact 95% upper bound is 0.737%
for a similar independent IDMT control file containing at least one false mark
(0/405), not a per-note or universal performance guarantee.
The broader experimental `--guitar-palm-mute` policy reaches
35/41 DI (85.37%, interval 70.8–94.4%), 31/34 amp (91.18%, 76.3–98.1%) and
43/53 on the first AG-PT test (81.13%, 68.0–90.6%), but some hardware
transfers remain below 80%. These are point-estimate gates, not population
precision guarantees. Reanalysis is required for older palm-mute evidence.
Distinct supplied stems, neural estimates, prepared recording manifests and DSP-only
analysis abstain, including after changing a prepared session's clock.
Saved pull-off evidence without an explicit selection does not print.
Treat all cues as evidence to review, not verified playing instructions. TAB PDFs use step/string cues and MusicXML uses note-linked technical
text. Notes, timing, fingering, playback and stem audio are unchanged.
See [round-two guitar motion and palm-mute evaluation](research/guitar-motion.md)
and the [historical round-one evaluation](research/guitar-technique.md).
Bends, slides, hammer-ons, vibrato and dead notes remain unmarked.

Run `make check` for model-free tests and the static Python checks.
See [development and tests](usage.md#development-and-tests) for setup and separate checks.

Studio's estimated score chords use tuning-corrected harmonic chroma, bass context,
the estimated global key, and a smoothed chord sequence. The mix/single-stem and
explicit DSP multiple pitched stem routes use separately selected decoder parameters.
Other multiple pitched stem backends retain the note-grid harmony map pending validation.
The estimates remain hypotheses;
supplied chords and existing score key-spelling rules take precedence. The arrangement exports
`chord-chart.md` from the same score markings as `cues.md`, with provenance for each event.
The guide and practice files represent the machine allocation, not independently proposed
live roles. A copied rehearsal package from `python -m research.rehearsal_package` resolves
its source audio and MIDI references against the original saved variant without changing
its resume state. Optional `--proposed-cues /path/to/proposal.md` labels a copied proposal
with the machine-guide distinction. See
[chord recognition accuracy](research/chord-accuracy.md) for the reproducible
evaluation commands and data scope.

For labelled separation benchmarks and controlled live-like conditions, see
[the offline research utilities](research/README.md). They use separate external data
and do not change the default separation path.
