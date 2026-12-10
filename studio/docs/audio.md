# Local audio analysis

Call `acoustic.analysis.analyze_audio(mix_path, output_dir, bpm=None, beats_per_bar=4,
steps_per_beat=2, stems=None, backend="auto", first_downbeat=None)`. The return value is also saved
as `output_dir/source.json`.
Supply a fresh output directory for each job. The mix and supplied tracks are copied there.
WAV, AIFF, FLAC and other libsndfile formats are decoded locally. Other supported formats use
the local FFmpeg executable. Analysis uses a 22,050 Hz mono mixdown. Stereo vocal tracks also supply a side channel. Archived audio retains its
original channel count, rate and format.

## Backends

| Selection | Evidence produced |
| --- | --- |
| Supplied stems | Original files and their caller-provided names. Supply time-aligned exports with equal durations. |
| `dsp` | Original mix and spectral candidates. No extracted instrument stems. |
| `demucs` | CPU HTDemucs estimates for vocals, drums, bass and grouped accompaniment. |
| `demucs-6s` | CPU HTDemucs six-source estimates including guitar and piano. |
| `auto` | Use supplied stems first. With Demucs installed, prefer a cached six-source checkpoint and otherwise select four-source. Use DSP if Demucs is absent. |

A selected model failure raises an error. The default checkpoint cache is `models/torch`
under the [assets root](music-copy.md#runtime-and-assets). On this Mac, the cached checkpoints
are in the main checkout. From another worktree or checkout, run
`export MCOPY_ASSETS_ROOT="$HOME/Projects/music/music-lab/studio"`. Set `TORCH_HOME` to use another cache.
Demucs downloads its public
checkpoint on first use unless it already exists. To prepare the six-source cache, explicitly choose `demucs-6s` once. Choose `demucs` to prepare or force four-source. The input audio is processed on this
computer. Install the project dependencies and optional model extra with
`uv sync --extra separation`. The model extra pins Demucs 4.0.1, Torch 2.5.1 and Torchaudio
2.5.1. Use Python 3.11 or 3.12 on Apple silicon and install FFmpeg for compressed input.
Model labels are estimates and may include bleed.

### Optional polyphonic note model

Run `uv run --extra separation python -m acoustic.setup_model` to install the public
Spotify ICASSP 2022 Basic Pitch checkpoint under `models/basic-pitch/nmp.onnx`. Install the
ONNX Runtime dependency in the same environment. The installer checks the SHA-256 digest
before publishing the file. The CPU runtime checks it again before inference.
The Apache-2.0 model originates from Spotify's [Basic Pitch repository](https://github.com/spotify/basic-pitch/tree/fa5997af0a8210982619003269994a1be25eddf3).
The 22.05 kHz overlapping inference windows and output tensor names follow
[Spotify's model interface](https://github.com/spotify/basic-pitch/blob/fa5997af0a8210982619003269994a1be25eddf3/basic_pitch/inference.py).

With a verified model and a backend other than `dsp`, bass, piano, guitar, keys, synth
and grouped accompaniment use note and onset activations. The local decoder detects sustained
activation and splits repeated attacks. `tracks[].model_notes` retains the pre-quantization
pitch, start, end and score. Nearest-boundary quantization maps its attacks and releases to
the original recording's grid. A short span occupies at least one real cell. The raw model
MIDI and spans retain all detections. On the playable grid, a bass fundamental supported
by harmonic analysis can suppress a competing model octave. Non-octave ensemble notes survive. Spectral-only pitches remain in
`tracks[].spectral_candidates` for review. Repeated same-pitch attacks mapped to one cell
appear in `grid_collisions`; the raw MIDI preserves each attack.
Vocals, drums and unseparated mixes use the DSP transcription path.

## Component handoffs

- `acoustic.media` archives and decodes files. A `SeparationStrategy` returns
  `EvidenceTrack` records containing the name, media path and origin. A custom strategy can be
  injected into `AudioAnalyzer`. Decode and model errors retain the stage and chained exception.
- `acoustic.rhythm` ranks spectral flux peaks between 55 and 300 BPM and compares low-register
  accents at half and double the pulse. Longer recurring intervals refine a steady clock.
  A less stable performance uses local onset alignment. A supplied BPM fixes the spacing.
  Weak rhythmic evidence produces an
  explicitly labeled 120 BPM editing grid. First activity, onset phase and repeating low-register
  accents generate a ranked first-downbeat candidate. A distinct opening attack after lead-in
  can anchor the grid when subsequent accents leave meter phase ambiguous. Weak or conflicting evidence sets
  `first_downbeat.uncertain`. Set `first_downbeat` to an original timestamp in seconds to
  override the bar phase. Prior audio stays in timestamped pickup or preroll bars; bar numbering
  includes the prefix. Unequal final cells end at the original source duration.
- `acoustic.features` provides spectral peaks, triad candidates, pitch-class key matching,
  envelope and waveform measurements. Confidence scores are heuristic.
- `acoustic.transcription.GridTranscriber` accepts one mono track and an existing grid.
  It returns bar phrases, quantized source events, per-bar RMS in dBFS, uncertain bars and
  effect measurements. Bass and vocal evidence uses harmonic series. Vocal pitches must persist
  across overlapping frames, and a second line needs support beyond the lead's harmonics.
  A separate stereo center/side check can identify an octave candidate when the two notes
  have different spatial gain and phase behavior. Panning, echoes and separation artifacts
  can still obscure attribution. Numbered sources retain their own labels and use their
  instrument family's backend and role.
  Use `steps_per_beat=1` for quarter notes, the programmatic default 2 for eighth notes, and 4
  for sixteenth-note riffs. The `studio run` CLI defaults to 4 on new audio files; supplied
  prepared timelines retain their grid. Short cells provide less evidence for low pitches.
  A drum stem maps independent low, body and high spectral attacks to kick, snare and
  hi-hat candidates. They can share a grid cell. Simultaneous rises in several high bands
  can suggest a new attack over a sustained cymbal. The three proxies leave cymbal type,
  sticking and densely overlapping hits uncertain.
- `acoustic.analyzer.AudioAnalyzer` coordinates those services. It measures proposed pitch energy in the mix, stem-sum residual, and relative bar energy.
  For automatic separator estimates, quiet signals far below the aligned mix can be withheld
  from the playable grid. A low-passed bass estimate that shares phase with strong
  accompaniment during a quiet drum passage can also remain unattributed across consecutive
  bars. The evidence includes the measurements. `unattributed_steps` protects those cells
  from replacement while their source status remains unknown. Supplied stems keep their own
  pitch evidence at low relative levels.
  `acoustic.structure` ranks within-song recurrence, contour, activity and level. It lowers
  exact duplicate voices. `acoustic.section_features` compares bar chroma, rhythmic attacks
  and track activity. Local self-similarity changes propose segment boundaries. Approximate
  recurring sections and excerpts include the matching bar index and distance. Uniform or
  nonrepeating material may yield no recurring passage; labels remain candidates. Its output feeds
  the arrangement engine, which handles player assignments independently.

## Source MIDI

Every analyzed track includes a relative `midi_path` and a `midi_kind`. Files labeled
`raw_model_spans` use the note model's unquantized starts and ends. Files labeled
`quantized_source_candidates` use the estimated grid events, merge confirmed continuations
and preserve repeated attacks. Both use original recording seconds including lead-in and
trailing silence. MIDI uses the source's nominal BPM at 960 ticks per beat. Variable timing
is encoded directly in note timestamps. Drums use General MIDI channel 10. Velocity is a
fixed guide value. These transcriptions precede player assignment and simplification.

## Reading the evidence

`timeline[].beats` and event intervals use seconds from the start of the original. A final
partial bar has trailing empty score cells. Actual cell onsets are in `cell_starts`;
`cell_states` distinguishes unknown sound, rest and padding. `continuations` lists held MIDI
notes separately for every cell. Dense polyphonic reattacks can remain ambiguous. Missing active material appears in
`uncertain_regions`. A bar with activity and zero reliable events has null cells.
Scores cannot distinguish all sustains, ties, voices, pickups or ornaments.
A secondary vocal line requires persistent simultaneous pitch evidence in the vocal track.
Separate supplied backing vocals retain their own track. The software cannot establish singer
identity or whether a detected combination represents recorded harmonies.

Delay candidates compare attenuated, waveform-similar transients. Amplitude modulation
candidates measure periodic envelope changes on sustained material. Tail candidates estimate
a 20 dB decay from consistent isolated releases. Repeated playing, tremolo picking, natural
instrument decay and mic spill can produce the same measurements. Effects identify listening
candidates. They do not identify a pedal, plug-in, or exact parameter settings.

## Reproducible quality check

Run `uv run --extra separation python -m acoustic.quality out/acoustic-check --full`.
This composes an eight-second keyboard-and-kick recording, runs independent supplied-track and
master analyses, and writes `metrics.json` alongside every source manifest. Drop `--full` for
DSP and locally installed Basic Pitch runs without separation. The evaluation matches exact
MIDI pitch and onset within 80 ms, one observation per reference. The master evaluation pools
quantized attacks across pitched tracks. The raw model metric counts duplicate predictions
from different tracks. Beat error compares index-aligned onsets and reports both beat counts.
The benchmark does not measure instrumentation, vocal timbre, human playability or listening quality.

In a previous revision of the original 24-note keyboard-and-kick fixture, quantized F1 for the default eighth-note
grid was 1.0000 for the supplied keyboard, 0.8000 for unseparated DSP, 0.9412 for four-source
and 0.8571 for six-source separation. Earlier overlap-based scores on the two separated paths
were 0.9600 and 0.8727. Repeating with `--steps-per-beat 4` gave 1.0000, 0.8000, 0.9057
and 0.8136 respectively. Raw Basic Pitch onset error on the supplied keyboard was 26.02 ms;
mean beat error was 8.18 ms. These numbers describe this fixture only.

Importance uses recurrence, range, activity, attacks and within-bar loudness. Confidence
remains an independent estimate of transcription reliability. Active unresolved lead, bass
and drum passages can retain a required role and prompt manual review via `review_cue`.
A silent rest carries zero importance.

## Recorded guitar benchmark

Place the unmodified `01.wav` through `12.wav` and their matching JAMS files from
[EGSet12 record 11406378](https://zenodo.org/records/11406378) in a directory.
Run `uv run --extra separation python -m acoustic.setup_model`, then run
both comparisons on the same recordings:

```sh
uv run --extra separation python -m checks.guitar_accuracy DATA_DIR --output eighths.json
uv run --extra separation python -m checks.guitar_accuracy DATA_DIR --steps-per-beat 4 --output sixteenths.json
```

Each JSON records `steps_per_beat` (1, 2 or 4). The default is 2. Compare
`micro.quantized` and per-track scores. Four cells per beat allow faster changes to occupy
distinct cells. Shorter windows can reduce low-note evidence or split a strum across cells.
The raw model spans are independent of this setting. A change in F1 describes the tested
pitch/onset criterion; it cannot establish whether the finer score is easier to play.
The check verifies all 24 official MD5 digests before inference. Each file is a real solo
guitar performance supplied as an aligned guitar track. The analyzer estimates tempo,
bar phase, raw notes and score-grid attacks with its defaults. The benchmark reads
`note_midi` annotations from every string only after inference. A repeated unison on two
strings counts as two reference notes.

The evaluation matches exact MIDI pitches with onset differences up to 80 ms. It maximizes
the number of one-to-one matches and then minimizes the sum of matched onset errors. It
reports raw Basic Pitch and score-grid attacks separately. The latter excludes continuations.
Micro F1 pools the 12 counts before division. Individual strum attacks can diverge from the
half-beat notation grid. The test does not measure string/fret selection, duration, strum
direction, bend contour, score readability or source separation from a full band.

The 12 recordings contain 1,567 reference notes across 368.53 seconds. Raw estimates
matched 1,308 of 1,735 predictions (precision 0.7539, recall 0.8347, F1 0.7922).
The table records the previous revision’s nearest-boundary score-grid results.

| Grid | Estimated | Matched | Precision | Recall | F1 | Previous overlap-based F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eighths | 1,633 | 966 | 0.5915 | 0.6165 | 0.6038 | 0.5043 |
| Sixteenths | 1,716 | 1,148 | 0.6690 | 0.7326 | 0.6994 | 0.4652 |

The eighth-note score declined by 0.0096 on track 07. Sixteenth-note scores improved on all
12 recordings. The same public corpus was used to compare revisions. Generalization to unseen
performances needs independent evaluation.

Phrase difficulty uses simultaneous pitches, attacks per second, rapid register changes and
offbeat attacks. Percussion pitch numbers identify drum sounds and do not contribute to the
register-change score. `difficulty_evidence` records the inputs. Register changes are a proxy
for difficulty; actual fingerings or hand positions need instrument-specific arrangement checks.

The optional note model loads only for an eligible pitched track when the verified checkpoint
and ONNX Runtime are available. `note_model_status` records whether DSP was requested, the
track was ineligible, or the checkpoint or runtime was absent. A selected but corrupt model
raises an error.

**Correction (2026-12-04; [#67](../../docs/accuracy-claims-corrections.md#pr-67),
[#66](../../docs/accuracy-claims-corrections.md#pr-66)).** At audited revision `009d491`, the
facade defaulted to two steps and could reset a grid-4 session; named strings/brass were excluded
from harmony. New CLI and facade imports now default to four steps, while the lower-level direct
analysis API retains two. Omitted reanalysis options preserve the effective saved grid, including
the active prepared timeline in older sessions with contradictory session metadata. Explicit
changes create a new analysis revision. Incompatible Tsumugi guitar/technique CLI flags reject
before import (2), and missing requested families in explicitly supplied stems reject before
staging (1). Named strings, brass and woodwind contribute to harmony when active; silent and
empty layers do not switch the spectral route.
