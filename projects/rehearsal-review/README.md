# rehearsal-review

Compare one individual or band take with a passage from a recording-timeline bundle.
Keep the arrangement, presets, listening findings, and requested change for the next take
with the aligned audio and timing measurements.

## Run

Status is on demand. Run this local CLI in the canonical checkout at
`/Users/elsholtzia/Music/projects/rehearsal-review`. It uses Python 3.11 or later and uv.

```sh
uv sync --locked
uv run --locked python -m rehearsal_review /path/to/reference/manifest.json \
  --reference-start-sample 44100 --reference-end-sample 264600 \
  --take /path/to/take.wav --take-start 3.0 --delay-ms 80 \
  --arrangement rehearsal-v2 --preset lead-patch-v3 \
  --notes "The opening pickup sounds late." \
  --next-change "Play the opening pickup with the drummer." \
  --output outputs/take-02
```

- Passage bounds use samples of the prepared audio beside the manifest. The end is exclusive.
  The example selects 1–6 seconds at 44.1 kHz. Passages start at two seconds in length.
- Take start uses seconds on the take. A positive delay moves the read position later.
  Here the aligned take starts at 3.08 seconds. Omit the delay to search about ±750 ms
  around the nominal take start. Supply both values when automatic alignment is inconclusive.
- Use a local SoundFile-compatible take such as WAV or FLAC. The take is decoded into
  memory and resampled to the reference rate when needed. The excerpts retain native
  channel counts. Parts beyond the take are padded with silence and counted in the report.
- Use an arrangement revision or file reference. Repeat `--preset` for multiple presets.
  Pass the earlier `review.json` with `--previous` to compare the same passage.
  Supply listening findings with `--notes` once a person has reviewed the audio.

### Run in Docker

Build from this checkout. Use a host input directory containing the prepared reference bundle
and the take. Keep the manifest and its audio together. Results go to a separate host
directory. Source paths in container reports use the mount paths.

```sh
docker build -t rehearsal-review:local .
inputs=/absolute/path/to/rehearsal-inputs
outputs="$PWD/outputs/docker"
mkdir -p "$outputs"
docker run --rm --network none --user "$(id -u):$(id -g)" \
  --mount "type=bind,src=$inputs,dst=/inputs,readonly" \
  --mount "type=bind,src=$outputs,dst=/outputs" \
  rehearsal-review:local /inputs/reference/manifest.json \
  --reference-start-sample 44100 --reference-end-sample 264600 \
  --take /inputs/take.wav --take-start 3.0 --delay-ms 80 \
  --arrangement rehearsal-v2 --preset lead-patch-v3 \
  --next-change "Play the opening pickup with the drummer." \
  --output /outputs/take-02
```

The image uses Python 3.12 and production dependencies from `uv.lock`. If the previous review
is already under the output mount, pass `--previous /outputs/take-01/review.json` to compare it.

## Entry point

`rehearsal_review.py` checks the manifest's audio hash and timeline revision. It resolves the
audio inside the reference bundle and records the selected passage on both the prepared and
original recording clocks.

The timing check adapts the rise-in-energy, constant-shift, and median/p90 measurements from
the local Pretender Live `performance/work/attacks.py` and `timing_check.py` experiment.
It uses broadband onset correlation, one constant alignment, and local residual estimates
in four-second windows. It reports low-confidence windows as unsupported. A mix, stem,
or performance with different attacks can yield zero supported windows. Positive residuals
place take attacks later. Previous-take deltas use windows supported in both reviews.

## Results and recovery

Each run creates a new review directory with `reference.wav`, `aligned-take.wav`,
`review.md`, and `review.json`. Use the Markdown for listening and next-take notes.
The JSON stores reference and take hashes, alignment settings, supported windows, the
prior review reference when supplied, and the requested change. The JSON is written last.
Keep the original takes, prepared reference bundle, and past reviews. Run again with the
same inputs and a fresh output directory to regenerate the excerpts or add listening notes.

## Verification

```sh
uv run --locked python -m unittest discover -s tests -v
uv run --locked ruff check .
uv run --locked mypy rehearsal_review.py tests
```

Run the same unit suite inside the built image.

```sh
docker run --rm --network none --entrypoint python \
  --mount "type=bind,src=$PWD/tests,dst=/app/tests,readonly" \
  rehearsal-review:local -m unittest discover -s tests -v
```

The generated test recordings check a known 80 ms delay, silent input, reference digest
validation, equal excerpt lengths, previous-review comparison, and safe output paths.
A local Pretender smoke test recovered about 201 ms from a 200 ms offset of the real mix.
The Linux arm64 image recovered the same alignment and produced identical excerpt samples.
Onset correlations differed by at most 1.4e-15.
The isolated synth stem versus an existing synth render produced two supported windows
out of five. The full mix versus the same render produced aligned excerpts with zero
supported windows. The smoke test checked file and timing behavior. Listening review is
pending. For the next rehearsal, save the first human-reviewed take and link a second
take using the same reference passage.


## Local learning and monitoring

Measure recovery of known positive and negative offsets. Verify confident wrong alignments as well as timing errors before evaluating real takes.
This on-demand CLI has no persistent job counter. The [music dashboard](http://127.0.0.1:3000/d/music-projects) shows the observation scope.
See the [local evaluation plan](</Users/elsholtzia/Projects/Project Index/Projects/music-local-learning.md>) for the acceptance criteria.
