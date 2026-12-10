# TabCNN GuitarProFX pilot

The local TabCNN runner generates guitar note candidates for comparison. This experimental
tool runs independently of the automatic Music Copy score stage.

## Runtime

The original `environments/muscriptor` environment added `onnxruntime==1.31.1`,
`flatbuffers==25.12.19`, and `protobuf==7.36.2`. The other 75 package versions and the default
Music Copy environment were preserved. The environment grew by about 77.2 MiB. The model
file is 3,339,568 bytes.

The old MuScriptor environment is not installed in the current Studio layout. These historical
setup commands require restoring a compatible separate environment first. Use the existing
package versions as constraints when updating that environment.

```sh
mkdir -p runs/tabcnn-setup
uv pip freeze --python environments/muscriptor/bin/python > runs/tabcnn-setup/before.txt
uv pip install --python environments/muscriptor/bin/python \
  --only-binary=:all: --constraints runs/tabcnn-setup/before.txt \
  --requirements config/transcription-tabcnn.txt
uv pip check --python environments/muscriptor/bin/python
```

## Model and execution

The linked model assets are installed under the main checkout's `~/Projects/music/music-lab/studio/`.
From another worktree or checkout, run `export MCOPY_ASSETS_ROOT="$HOME/Projects/music/music-lab/studio"`
to select those weights.

See the [DAFx 2024 paper by Pedroza et al.](https://robust-guitar-tabs.github.io/) and the
[official weights](https://zenodo.org/records/11406378). This runner uses the
[cstr ONNX conversion](https://huggingface.co/cstr/tabcnn-onnx). The provider's README
contains the weight attribution and license information.

- Model path under the assets root is `models/transcription/tabcnn-gpfx/tabcnn-gpfx.onnx`.
- Provider revision is `886ead7d8b67db58503bd79f80781724dd33dd60`.
- SHA-256 is `8d9ce59157bdab37fb4816d32d7f29f3da0cdbf3c7876707c819af4d1f88e6b7`.
- ONNX Runtime uses CPU.
- Model input is 22,050 Hz audio, 192 CQT bins, and a nine-frame context.
- Model output is six string states with separate silence and open-string classes.
- Supported range is frets 0–19 in standard tuning.

```sh
environments/muscriptor/bin/python -m musiccopy.transcription.transcribe_tabcnn \
  --input /absolute/path/to/guitar.flac \
  --model "${MCOPY_ASSETS_ROOT:-$PWD}/models/transcription/tabcnn-gpfx/tabcnn-gpfx.onnx" \
  --output runs/tabcnn-example \
  --start 32 --duration 10
```

Outputs are `notes.json`, `frame-estimates.npz`, and `candidates.mid`. JSON includes clip-local
and absolute source times. MIDI starts at clip time zero and has a track for each string.
Choose a new output directory when prior results exist.

The pilot uses a Viterbi transition cost of 1.5 per string to smooth momentary changes.
Spectral attack detection estimates when the same fret is struck again. The NPZ retains raw
output. Mutes, slides, bends, and trills require separate notation review.

## Pilot observations

Fewer candidates after Viterbi reflect smoothing over frames of about 23 ms.
Candidate frames may still span more than two frets. The model lacks separate guitar
player identities and frets 20–21.

EGSet12 recording 01 has reference data. Frame-level string and fret F1 was 0.594 for raw
outputs and 0.596 after Viterbi on this one recording.

## Technical checks from the pilot

- Four tests passed for frame context, string order, fret limits, reattacks, and state transitions.
- Ruff, mypy, package compatibility, and the existing PyTorch MPS check passed.
- Reading candidate MIDI back preserved pitch and string with time error within 0.25 ms.
- Existing environment versions and earlier MIDI, MP3, and PDF hashes were preserved.
