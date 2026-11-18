# Local audio analysis

Call `audio_analysis.analyze_audio(mix_path, output_dir, bpm=None, beats_per_bar=4,
stems=None, backend="auto", first_downbeat=None)`. The return value is also saved as `output_dir/source.json`.
Supply a fresh output directory for each job. The mix and supplied tracks are copied there.
WAV, AIFF, FLAC and other libsndfile formats are decoded locally. Other supported formats use
the local FFmpeg executable. Analysis uses mono audio at 22,050 Hz. Archived audio retains its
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
under the project. Set `TORCH_HOME` to use another cache. Demucs downloads its public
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
pitch, start, end and score. Spectral agreement and model abstentions are labeled per event.
Vocals, drums and unseparated mixes use the DSP transcription path.

## Component handoffs

- `acoustic.media` archives and decodes files. A `SeparationStrategy` returns
  `EvidenceTrack` records containing the name, media path and origin. A custom strategy can be
  injected into `AudioAnalyzer`. Decode and model errors retain the stage and chained exception.
- `acoustic.rhythm` uses spectral flux autocorrelation to rank tempo candidates. The grid
  follows local peaks. A supplied BPM fixes the spacing. Weak rhythmic evidence produces an
  explicitly labeled 120 BPM editing grid. First activity, onset phase and repeating low-register
  accents generate a ranked first-downbeat candidate. Weak or conflicting evidence sets
  `first_downbeat.uncertain`. Set `first_downbeat` to an original timestamp in seconds to
  override the bar phase. Prior audio stays in timestamped pickup or preroll bars; bar numbering
  includes the prefix. Unequal final cells end at the original source duration.
- `acoustic.features` provides spectral peaks, triad candidates, pitch-class key matching,
  envelope and waveform measurements. Confidence scores are heuristic.
- `acoustic.transcription.GridTranscriber` accepts one mono track and an existing grid.
  It returns bar phrases, quantized source events, per-bar RMS in dBFS, uncertain bars and
  effect measurements. Pitch estimation compares spectral peaks in half-beat windows.
  A drum stem uses transient timing and broad spectral bands to distinguish three GM sounds.
- `acoustic.analyzer.AudioAnalyzer` coordinates those services. It measures proposed pitch energy in the mix, stem-sum residual, and relative bar energy.
  `acoustic.structure` ranks within-song recurrence, contour, activity and level. It lowers
  exact duplicate voices. `acoustic.section_features` compares bar chroma, rhythmic attacks
  and track activity. Local self-similarity changes propose segment boundaries. Approximate
  recurring sections and excerpts include the matching bar index and distance. Uniform or
  nonrepeating material may yield no recurring passage; labels remain candidates. Its output feeds
  the arrangement engine, which handles player assignments independently.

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

On the original fixture with 24 note attacks and 16 beats, a local Apple silicon CPU run gave
quantized pitch-and-onset F1 of 1.0000 for supplied keyboard, 0.8000 for unseparated DSP,
0.9600 for the four-source model and 0.8727 for six-source separation. The raw Basic Pitch
onset error on the supplied keyboard was 26.02 ms. Mean beat error was 8.18 ms. These
numbers describe this fixture only.

Importance uses recurrence, range, activity, attacks and within-bar loudness. Confidence
remains an independent estimate of transcription reliability. Active unresolved lead, bass
and drum passages can retain a required role and prompt manual review via `review_cue`.
A silent rest carries zero importance.

## Recorded guitar benchmark

Place the unmodified `01.wav` through `12.wav` and their matching JAMS files from
[EGSet12 record 11406378](https://zenodo.org/records/11406378) in a directory.
Run `uv run --extra separation python -m acoustic.setup_model`, then run
`uv run --extra separation python -m checks.guitar_accuracy DATA_DIR --output metrics.json`.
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

In one Apple silicon CPU run, the 12 recordings contained 1,567 reference notes across
368.53 seconds. End-to-end measurement took 6.109 seconds. Raw estimates matched 1,308 of
1,735 predictions (precision 0.7539, recall 0.8347, F1 0.7922). Score-grid attacks matched
846 of 1,788 predictions (precision 0.4732, recall 0.5399, F1 0.5043). These results use
default settings without fitting the system to these recordings.
