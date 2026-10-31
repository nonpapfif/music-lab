# Environment and evaluation tools

Use Python 3.12.15 and an independent `.venv`. `requirements.in` declares direct
dependencies; `requirements.lock` pins the full environment. Do not modify MusicCopyLab's
environment or run materials.

## Reproduce the environment

Run from the project root:

```bash
uv venv --python 3.12.15 .venv
uv pip sync --python .venv/bin/python requirements.lock
uv pip check --python .venv/bin/python
.venv/bin/python scripts/check_environment.py --output runs/environment.json
```

The probe checks NumPy/SciPy operations and MPS convolution/backpropagation. It does not
validate transcription accuracy. FFmpeg and FFprobe use the system installation.

## Small public-data subset

```bash
.venv/bin/python scripts/fetch_public_samples.py --output data/public/pilot
```

Fetch Guitar-TECHS P1 single notes and Set1 minor chords with DI/amp/MIDI, plus EGFxSet
Bridge open strings for clean, RAT, and digital delay. HTTP Range reads selected ZIP
members instead of saving whole archives. Record member CRC and SHA-256; do not claim
verification of the complete archive's published MD5.

Preserve source metadata and CC-BY-4.0 terms. These samples and automatic MIDI labels are
development fixtures, not a final benchmark. The release documents possible signal
misalignment up to 100 ms: [alignment notice](https://zenodo.org/records/14963133).

## Inspect DI/wet pairs

```bash
.venv/bin/python scripts/check_pair.py \
  --dry data/user/inbox/take01_single/dry.wav \
  --wet data/user/inbox/take01_single/wet.wav \
  --output runs/take01-pair.json
```

Record sample rate, channels, duration, peak, hashes, and windowed energy-lag candidates.
Positive `wet_lag_ms` means wet arrives later. Combine channel energy to avoid phase
cancellation. Do not shift audio automatically. Effects can move envelope peaks, and a
search-boundary peak remains unresolved.

## Note evaluation

Required CSV columns:

```csv
start_seconds,end_seconds,midi_pitch,kind
0.2,0.8,64,performed
```

This is a format example. `kind` is `performed`, `effect_pitch`, or `effect_repeat`.
Keep timestamps in seconds and MIDI pitch. Preserve extra labels, but do not assume the
current evaluator interprets them.

```bash
.venv/bin/python scripts/midi_to_notes.py --input labels.mid --output runs/labels.csv
.venv/bin/python scripts/evaluate_notes.py \
  --reference runs/labels.csv --estimate runs/estimate.csv --output runs/metrics.json
```

The MIDI importer handles tempo changes and retains source tracks/channels. Imported
notes are labeled `performed`, so use suitable source MIDI. Nonzero pitch bends are
rejected rather than silently flattened. Importing automatic labels does not review them.

Evaluate precision/recall/F1 at 10/25/50 ms onset tolerance and 50 cents pitch tolerance.
Optional offset tolerance is max(50 ms, 20% of reference duration). Empty reference and
estimate produce `null`, not a perfect score.
[Evaluation reference](https://mir-eval.readthedocs.io/latest/api/transcription.html).

The original CSV tools do not score continuous contours or strum grouping. Later prototype
workers and their limits are described in [local-worker.md](local-worker.md).

## Code checks

```bash
.venv/bin/pytest -q
.venv/bin/ruff check scripts tests
.venv/bin/ruff format --check scripts tests
.venv/bin/mypy scripts tests
```

See [optional recording instructions](user-input.md).

## Initial setup snapshot

On October 31, 2026, the initial setup verified arithmetic, MPS backpropagation, and CQT.
It acquired 22 audio files and two MIDI files, checked hashes/decoding, and imported 142
single-note and 135 chord events. Those are release event counts, not reviewed truth.
The initial 11 regression tests, Ruff, and mypy passed. Self-matching labels checked the
evaluator interface, not model accuracy. Evidence remains in `runs/setup-2026-10-31/`.
