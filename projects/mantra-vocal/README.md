# Mantra Vocal

Edit Mantra presets and measure their response to controlled inputs. These tasks run on demand.

## Create and check a preset

Run from this project root with Python 3.12. The builder uses the binary preset codec from the
sibling Quad Cortex Tone project. The example edits a copy of the installed preset and writes
it to a temporary directory. Pass another Mantra preset as `source` to use a different template.

```sh
work=$(mktemp -d)
PYTHONPATH="$PWD:$PWD/../quad-cortex-tone" python3 - "$work" <<'PY'
import sys
from pathlib import Path

from mantra_presets import build_mantra
from neural_preset import load

source = Path("/Library/Audio/Presets/Neural DSP/Mantra/Default.xml")
target = Path(sys.argv[1]) / "Room Preview.xml"
build_mantra(source, target, {"reverbActive": "true", "reverbAmountMain": "0.18"})
preset = load(target, "mantra")
print(preset.field("reverbActive")[1], preset.field("reverbAmountMain")[1])
PY
```

The read-back prints `true 0.18`. The file uses Neural DSP preset bytes despite its XML suffix.
The builder uses the codec's [verified save](../quad-cortex-tone/README.md#edit-a-preset).
Run the preset test with `PYTHONPATH=../quad-cortex-tone python3 -m unittest discover -s tests`.

## Measure Mantra FX

Run from this project root with Apple command-line tools, the Mantra Audio Unit, and Python with
NumPy and SciPy. The local checks used Python 3.12.15, NumPy 2.5.5, SciPy 1.18.1, and Mantra
1.2.1. The Swift offline host `scripts/render_fx.swift` opens the installed AU and produces stereo
output from synthetic mono samples and optional MIDI. The Python drivers measure effect
parameters and free-running modulation.

```sh
work=$(mktemp -d)
python3 scripts/measure_fx.py "$work/fx" --group 0 --workers 1 --repeats 1
python3 scripts/measure_rate.py "$work/fx/host" "$work/fx-rates.csv"
```

The FX smoke runs the three Harmonies Level conditions and writes `raw.csv` and `fx-sweep.csv`.
Omit `--group` to measure the full matrix and produce the A/B WAV and its cues. The modulation
run writes 27 measurements to a separate CSV. Keep measurement output outside Git. See the
[measurement method](references/fx-measurements.md) for interpreting each column.

## Saved presets and vocal measurements

Saved Mantra presets for manual editing are in the `kick-back/` and `universe/` subdirectories
of `~/Music/mantra-kick-back-and-universe-reference`. Earlier stereo-side comparisons and the
original stem measurements are in `~/Music/kick-back-and-universe-vocal-analysis`.
Pitch intervals inferred from separated stems are candidates. Harmonies and Doubler settings
are suggestions for recreating the vocal parts.

## Docker preset editing

From this checkout with the sibling Quad Cortex Tone project present:

```sh
docker build --build-context qc_src=../quad-cortex-tone -t mantra-vocal:local .
docker run --rm --network none \
  -v "/absolute/path/to/presets:/inputs:ro" -v "/absolute/path/to/output:/outputs" \
  mantra-vocal:local -c 'from pathlib import Path; from mantra_presets import build_mantra; build_mantra(Path("/inputs/source.xml"), Path("/outputs/result.xml"), {"reverbActive": "false"})'
```

The image uses the existing binary preset codec and requires an explicit input template.
Mantra AU rendering and FX measurement use the macOS host. The image produces the edited preset
in the output mount, which the host can read back before auditioning it.
