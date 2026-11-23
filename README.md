# Mantra Vocal

Review vocal roles for arrangement work, build Mantra presets, and measure their response to
controlled inputs. These tasks run on demand on macOS.

## Create and check a preset

Run from this project root. Python 3.12 uses the binary preset codec from the sibling
Quad Cortex Tone project. The default template is the installed
`/Library/Audio/Presets/Neural DSP/Mantra/Default.xml`. `mantra_presets.py` also accepts aligned
section presets as input. The example generates one new preset in a temporary directory.

```sh
work=$(mktemp -d)
PYTHONPATH="$PWD:$PWD/../quad-cortex-tone" python3 - "$work" <<'PY'
import sys
from pathlib import Path
from mantra_presets import save_vocal
from neural_preset import load

output = Path(sys.argv[1])
save_vocal(output, "Room Preview", {"space": "room"}, 0.1)
preset = load(output / "Room Preview.xml", "mantra")
print(preset.field("reverbActive")[1], preset.field("reverbAmountMain")[1])
PY
```

The read-back prints `true 0.18`. The file uses Neural DSP preset bytes despite its XML suffix.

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

## Vocal profiles and playback

The local KICK BACK and Universe profile records the segment timebase, model inputs, lead and
backing overlap, and proposed pitch intervals. Restore this profile at
`profiles/kick-back-and-universe.json` from the local reference collection when needed. A pitch
tracked in a separated stem remains a candidate. Distinct entries with separate lyrics or timing
need staging as separate sung roles. Harmonies and Doubler are optional recreation choices.

- The working preset banks, section notes, playback examples, and original evidence live in
  `~/Music/mantra-kick-back-and-universe-reference`. Its `kick-back/` and `universe/`
  subdirectories hold the section presets. The existing arrangement batch uses `kick-back/`.
- Preserve `~/Music/kick-back-and-universe-vocal-analysis` for earlier stereo-side comparisons
  and original stem measurements. The sources and measured values predate the project split.
- The canonical Mantra skill remains in the local iCloud Skills directory. Its reference
  folder keeps the original measurement tables. Its `assets/fx-ab.wav` is the A/B reference.

Next, compare one representative lead/backing phrase with its dry recording and log the plugin
read-back and the listening decision separately.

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


## Local learning and monitoring

Use existing AU measurements to predict an unseen setting and score it on a different dry phrase. Keep singer acceptance separate.
This on-demand CLI has no persistent job counter. The [music dashboard](http://127.0.0.1:3000/d/music-projects) shows the observation scope.
See the [local evaluation plan](</Users/elsholtzia/Projects/Project Index/Projects/music-local-learning.md>) for the acceptance criteria.
