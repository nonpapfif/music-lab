# Quad Cortex Tone

Read and edit the binary trees in Neural DSP preset files with `neural_preset.py`.
The Mantra preset builder uses the same codec.

## Edit a preset

Run from this project root with Python 3.12. Supply an existing binary preset and a new
output path. This example edits a unique `gain` field in a Nolly X preset.

```sh
python3 - /path/to/source.preset /path/to/output.preset <<'PY'
import sys
from pathlib import Path

from neural_preset import load, write_preset

source, target = map(Path, sys.argv[1:])
write_preset(load(source, "nolly-x"), target, {"gain": "0.75"})
print(load(target, "nolly-x").field("gain")[1])
PY
```

The command prints `0.75`. The codec checks the binary structure and reads back edits.
It rejects any output path that names the source, including links to it. The codec writes
and checks a temporary file in the destination directory, then atomically replaces the destination
while keeping its existing permission bits. Explicit ACLs and extended attributes from the old
file are not copied. Hard links continue to point to the old file.

An output symlink stays in place and its existing referent is the destination. Dangling output
symlinks are rejected. The destination directory must allow the temporary file and replacement.
Run `python3 -m unittest discover -s tests` to verify a synthetic preset byte for byte.

## Docker preset editing

```sh
docker build -t quad-cortex-tone:local .
docker run --rm --network none quad-cortex-tone:local
```

The default command checks that the codec imports. To edit a preset, mount the source
read-only and a separate output directory. Run the codec with the image's Python entry point.
