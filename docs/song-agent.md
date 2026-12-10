# Integrated song analysis

## Execution

Status: on demand. The root Python 3.11+ command is `tools/song_agent.py`.
Run from the checkout root with FFmpeg, the installed Studio and Tone environments
and local model assets. The component directories are the **executing checkout**,
not the main asset checkout. The Studio environment runs timeline, separation,
transcription, key and arrangement commands. Studio's separation CLI starts the
isolated MSST interpreter. Tone's environment runs guitar and vocal FX and the
installed MiniFreak V matcher. The root orchestrator imports neither component.

```sh
export MCOPY_ASSETS_ROOT="$HOME/Projects/music/music-lab/studio"
python3 tools/song_agent.py run /path/to/reference.flac /path/to/new-run \
  --artist-song artist-song --title "Artist - Song" --version official-audio \
  --kind studio --source-url 'https://example.com/recording'
```

The source can be an existing audio or local video file supported by the timeline
decoder. `--start` and `--end` select an interval in input seconds; the default
uses the full recording. Give the actual recording version, not just the song.
The existing `tools/song_analysis.py` lookup remains unchanged. Check that note
and its earlier evidence before choosing a new run.

Use `--studio-python` or `--tone-python` to select another installed interpreter
without syncing or reinstalling dependencies. Supply a known BPM with `--bpm`
only when independently confirmed. The generated grid is otherwise a candidate.

The studio separation default is the installed six-source BS Roformer SW model.
For a new live source, `--kind live` selects the
[live timeline clock](../studio/docs/recording-timeline-usage.md#live-recording-clock)
before separation. It leaves the normal studio clock and explicit known BPM
unchanged. Existing recording bundles retain their saved bar clocks; refined
sections repeat the selected live method only when that original clock used it.
The live option also selects the merged local
`live-video-ensemble` profile (SW vocals/guitar/bass/drums; named Mega piano
and synth). No automatic fallback to the studio separator is made. Explicitly
choose another local model and compatible targets when the sound inventory
warrants it. In particular, the six-source default does not isolate synth
independently of piano and other. A named-synth/non-band extraction can use:

```sh
python3 tools/song_agent.py run /path/to/reference.flac /path/to/named-run \
  --artist-song artist-song --title "Artist - Song" --version official-audio \
  --kind studio --separation-model mvsep-mega-53 \
  --targets vocal drums bass guitar piano synth brass strings
```

These are **model output candidates**, not evidence that all named instruments
are present. Do not select overlapping aggregate and component labels (such as
keys with piano/synth or strings with individual string instruments) for an
arrangement. The live profile may support fewer named layers than the complete
Mega registry. For an already prepared recording and aligned stems, give
`--recording-bundle` and `--stem-bundle` pointing to their v1 manifests. Both
are verified against the original input hash, version, timeline and exact audio
clock. Reused bundles are evidence review, not new separation.

The standalone Basic Pitch and DSP transcription manifests retain their
independent raw and quantized candidate evidence. For the final rehearsal
package, the agent calls the normal `studio run --backend auto --profile
band-live` path with `--stem-bundle` and the exact recording manifest.
Recognized synth stems use Studio's automatic Tsumugi route when its assets
are available, unless an explicit Basic Pitch synth pitch option is selected.
The arrangement command uses the optional heavy-model lock in this case and
records any actual Tsumugi checkpoint identities alongside its source evidence.
New song-agent runs freeze the optional Tsumugi checkpoint identity when
recognized synth stems are requested or present in the supplied bundle. The
actual bundle labels take precedence over requested targets. Unused synth
checkpoints do not affect non-synth run resumption. Old configurations and runs without the checkpoint retain
Basic Pitch. The standalone Basic Pitch note stage retains its explicit method.
This preserves the separation model and guitar output hashes rather than
treating the stems as unclassified uploads. Studio's own model-assisted grid, score-loss mitigations and
non-band coverage are therefore used when available rather than substituting
the standalone DSP-only grid for the arrangement. Its model status and
source/chord evidence are recorded separately.
The verified separated-guitar decoder adds an explicit provenance field to
the raw transcription layer and model-assisted source track only when used.
The draft includes this marker and the source's guitar technique candidates
with bar and note evidence; absence means unconfirmed, not normal picking.
Studio only runs the current technique detector for a dedicated model-assisted,
unprepared, user-supplied guitar recording whose samples match the reference.
The agent always uses a prepared recording bundle and separated stems, so its
current song workflow never satisfies that gate. Its technique candidates are
therefore unconfirmed; it does not relabel a separated stem as an isolated DI.

The initial full-song section map uses beat-synchronous chroma, MFCC, band
activity and spectral recurrence on the proposed bar grid. Its repeating
groups and functional role names are candidates for rehearsal review.
After DSP transcription, the agent runs the timeline command with its
existing section-evidence option against the exact prepared audio and bar
clock, adding phrase similarity and hook evidence. It records this alternate
candidate revision separately and preserves the original timeline revision
and stem identities. See the [section accuracy benchmark](../studio/research/structure-accuracy.md)
for the evaluated scope and remaining label uncertainty.

When available, pass the independently fitted guitar/vocal JSON calibrations
matching the executing component schema. Vocal schema 3 remains the normal
calibration; a schema-2 calibration is not compatible. An explicit
`--vocal-tune-calibration PATH` selects the schema-4 Tune opt-in in place of
`--vocal-calibration`; the report retains its singer-dependent limitations.
New runs require the corresponding calibration schema for each flag. Existing immutable
schema-4 runs admitted under the old flag can resume with the identical saved options.

```sh
  --guitar-calibration /path/to/guitar_fx_model.json \
  --vocal-calibration /path/to/vocal_calibration.json
```

Add `--synth-pitch-combined` for the guarded general synth decoder, or
`--synth-pitch-ranker` for the experimental MiniFreak-specific path.
They are mutually exclusive and off by default. The selected flag goes to
both the raw-note and arrangement CLIs when an explicit recognized synth
stem exists. The draft states whether the opt-in was actually applied.

The evidence-only guitar inverse matcher runs when a neutral DI library is
supplied and is enabled by default in that case; disable with `--no-guitar-tone`.
Without a library it is not requested, so its absence does not affect exit status.
Supply the library explicitly:

```sh
  --guitar-tone --guitar-probe-library /path/to/independent-di-library.json
```

The library follows the Tone matcher format (a list of rows with audio paths);
the agent freezes its manifest and audio hashes. The matcher uses the
existing guitar calibration if supplied and one four-second (or shorter)
representative window per named guitar layer. It prioritizes the strongest
measured layer-energy window, or the first window when no layer energy was
measured. An aggregate guitar stem is one part; it is not silently divided
into lead and rhythm. An explicitly requested but unsuccessful match remains
unconfirmed or partial. Older run configurations without a guitar-tone option
can resume with or without `--no-guitar-tone`; a newly saved option stays frozen.
Each successful part links the original Nolly X proxy report, requested and
actual interval, measured A/B loss, unverified probe independence, and actual
QC candidate blocks. No hardware, preset application or exact effect
identification is claimed.

Without calibration, the component commands use their signal-only rules.
Guitar and vocal FX cover successive windows using the respective CLI
analysis durations. The last short window is explicitly unconfirmed.
A guitar analyzer's exact quiet-signal abstention is recorded as an unconfirmed,
non-retryable window with its producer stderr checksum; it does not invent a
negative effect finding or prevent a completed step from being reused.
Other tool failures leave the step partial or unconfirmed, so resume retries
them in a new immutable attempt.
The guitar FX and synth tone steps use the executing checkout's normal
merged entry points and never run a branch snapshot.
The MiniFreak matcher receives an exact 12-second (or shorter whole-second) stem
window and raw candidate notes from that same clock. The window with greatest
summed fully contained candidate note duration is selected, leaving a 100 ms
trailing reference window. Boundary-crossing candidates are excluded rather than
given invented note releases; the receipt records the excluded count. This is a representative audition,
not evidence for the patch throughout a song. An explicit
`--synth-factory-list` limits the factory list; the matcher otherwise selects
its own candidates. No device or MIDI hardware is accessed.

When sharing a heavy-model host, `--model-lock /path/to/work-root` respects
`sep.lock` and `sep.reserved`. An occupied or reserved window leaves the
step unconfirmed for a subsequent resume. If a supervisor uses a queue, obtain
the window through that queue before starting the batch; the orchestrator can
run inside an already acquired exclusive window without taking a second lock.

## Evidence and resume

The run directory is new on the first invocation. `run.json` records the
selected input, asset/checkpoint hashes, model choices and options. Each step
publishes a separate immutable `<step>/<attempt>/evidence.json` and its
`evidence.sha256` receipt checksum. Its record
contains source path and SHA-256, exact source interval, dependency evidence IDs,
the tool and executing commit, model hash (or null), commands and streams,
confidence (null when uncalibrated), analyst, reviewer, listening status, limits,
status, original measured values and artifact hashes. Prepared-clock timestamps
are not original-video timestamps; add the recording trim offset.

Completed steps are reused only after both the receipt and its artifacts have
been checked against the saved hashes. The key and guitar tone projections
must also match their verified producer reports. An unsealed receipt from an earlier implementation
is not reusable; start a fresh run, optionally with its verified input bundles.
With the same arguments and `--resume`, unavailable, partial,
or failed steps are attempted in a fresh attempt folder. Prior results remain
untouched. Successful measurements from an earlier checkout retain their
original commit; start a new run to compare two tool versions. If the input,
calibration, checkpoint or other frozen options differ, resume is refused.
If the Basic Pitch checkpoint is not installed, the dependent raw-note and
model-assisted arrangement steps remain unconfirmed; independent measurements
still run. Start a fresh run if the checkpoint becomes available.

The draft and its evidence index are in the newest `drafts/<attempt>/`. A
missing component, model, unsupported layer or failed command is visible.
An invalid key report is a failed, retryable step. A fallback timing grid is
not a measured musical tempo and is labeled separately in the draft.
A verified v1 bundle without tempo provenance remains usable; its grid is
labeled as such with unknown provenance, and the musical tempo is unconfirmed.
The note links to full underlying measurement files, raw note candidates and
arrangement decisions. Only machine candidates are asserted. In particular,
all instrument presence, score accuracy, exact FX and human listening remain
subject to review. Band coverage is only coverage of modeled source phrases;
it is not a guarantee of coverage of every sound in the mix.

- Exit 0: every requested evidence step completed.
- Exit 2: a draft was delivered with unavailable, failed or partial steps.
- Exit 1: input/configuration/integrity error, or a fatal publication error.

## Synthesis

The default writes a complete deterministic draft and a
`synthesis-prompt.txt` for the calling Codex/Claude Code session. The LLM may
prioritize verified evidence, but is not allowed to introduce new measured
musical claims. It returns only a JSON object with all exact evidence IDs:

```json
{"evidence_order": ["recording/...", "sections/...", "separation/..."]}
```

Use the **actual** IDs in the prompt, not these example placeholders. Render
the response in the same draft directory:

```sh
python3 tools/song_agent.py synthesize /path/to/run/drafts/ATTEMPT /path/to/order.json
```

The renderer checks the source evidence and artifact hashes, rejects extra
fields, missing IDs, duplicate IDs and unknown IDs, and regenerates values
from evidence rather than trusting the model response. No raw LLM prose is
published as a measured finding. Manual listening or reviewed narrative can
be appended to the eventual song note with its own method and attribution.
This command does not write into `analysis/`.

For an optional local OpenAI-compatible MLX endpoint, use both
`--local-endpoint http://PRIVATE_IP:PORT/v1/chat/completions` and
`--local-model MODEL_ID`. Only measured claim text, not audio, is sent. The
endpoint must be localhost or a private/link-local IP; no public API, proxy,
or HTTP redirect is used. Invalid output leaves the deterministic draft and
an error receipt. MOSS and agy are not integrated into product inference.
The 2026-12-03 matched listening gate found no demonstrated incremental
accuracy: MOSS's apparent guitar accuracy was an always-negative prediction
that missed all three positive effect labels, and agy's perfect isolated
instrument-family score had no blind mixture comparator. The evaluation
tools remain available for a larger, independently labeled comparison.

## Verify

Run from the root:

```sh
python3 -m unittest discover -s tools
```

Run `make check` in Studio. The independent test
`studio/tests/test_song_synth_reference.py` verifies audio and MIDI excerpt
alignment. The 2026-12-03 reusable evaluation entry points are:

```sh
python tools/song_agent_eval.py --round-root /path/to/accuracy-20261203 \
  --output /path/to/new-parity-run --assets-root "$MCOPY_ASSETS_ROOT" \
  --types key notes vocal_fx \
  --vocal-benchmark-root /path/to/accuracy-20261203/vocal-fx/revision-2
python tools/song_agent_arrangement_eval.py --round-root /path/to/accuracy-20261203 \
  --output /path/to/new-arrangement-parity-run --assets-root "$MCOPY_ASSETS_ROOT"
python tools/song_agent_round2_eval.py --round-root /path/to/accuracy-20261203 \
  --output /path/to/new-round2-parity --assets-root "$MCOPY_ASSETS_ROOT" \
  --groups sections combined ranker ranker-slakh vocal guitar
python tools/song_agent_audio_eval.py prepare /path/to/accuracy-20261203 /path/to/new-listening-run
```

The round-two parity harness runs the normal producer subprocesses on fixed
held-out sources and compares the integrated projection against an independent
direct command. It uses the existing experiment metric environment for note
scores and the section worker's mir_eval path for section scoring.
The separate `--groups live` run executes two live separators and requires an
exclusive heavy-model window. `--groups replay --replay-run PATH` independently
replays the refined sections and synth renderer of an existing complete song run.
`--groups refined --replay-run PATH` checks only the song's refined sections;
`--groups dsp-harmony --replay-run PATH` independently replays the saved DSP
producer and compares its note arrays, MIDI bytes, source and harmony projection.
`--groups ranker-slakh` reproduces the supplemental out-of-domain Slakh pad
ranker case (not a recommendation for that domain).
`--groups synth-tone` checks the actual excerpt and matcher on a fixed
held-out MiniFreak clip using the previous benchmark's explicit factory list.

The parity harness requires NumPy and mir_eval in its own testing environment.
It uses held-out source labels only for scoring and directly compares the
independent component CLI on the same prepared input. Isolated benchmark
stems are explicitly supplied, so this is an integration test, not a new
separation-accuracy score. The listening harness creates anonymous test clips;
MOSS inference requires its own environment and an exclusive shared model
window. Neither benchmark writes into the canonical song notes.

The MOSS harness uses the installed local weight directory and a dedicated
Python environment with Torch 2.9.1, Torchaudio 2.9.1 and Transformers 4.57.1.
After acquiring the shared heavy-model window, run:

```sh
/path/to/eval-env/bin/python tools/song_agent_audio_eval.py moss \
  /path/to/listening-run \
  "$MCOPY_ASSETS_ROOT/models/music-understanding/MOSS-Music-8B-Instruct" \
  /path/to/sep.lock OWNER_ID --device mps
```

The installed checkpoint's audio-config mapping is adapted in memory to
WhisperConfig; the installed model files are not changed. The harness
checks lock ownership and saves all model file hashes, raw responses,
strict category scores and running receipts. Use a new attempt name to
retain a failed prior run. This experiment does not enable audio-model
inference in the song-agent product.

For the two archived full-song demonstrations, the experiment helper
`studio/research/song_agent_legacy_bundle.py` adopts the retained input FLAC and
stages exact copies of prior local stems. It validates input identity, each
model job and raw-manifest identity, delivered FLAC SHA-256 and sample clock,
then measures the delivered-layer map and validates the new v1 bundle.
These runs reuse earlier separations; they are not fresh live-profile validation.

**Correction (2026-12-04; [#45](accuracy-claims-corrections.md#pr-45),
[#64](accuracy-claims-corrections.md#pr-64), [#66](accuracy-claims-corrections.md#pr-66)).** Parity
means equality to standalone CLIs, not accuracy; their benchmark and provenance caveats carry over.
The later audit did not rerun fresh full-song separation or verify canonical notes in synthesis
context. At audited revision `009d491`, a Tsumugi guitar run on a verified SW bundle could
carry an incorrect `guitar_from_mix: true` marker. New Studio analyses mark only the actual
verified Basic Pitch route. The song agent does not pass specialist guitar or
keys flags; its model-assisted arrangement now inherits the measured Studio
synth default.
The evaluation CLI now rejects an omitted `--replay-run` before creating the destination.
A supplied nonexistent run path can still fail after output creation, so verify that the run
contains its `run.json` manifest and use a fresh destination after such a failed attempt.
