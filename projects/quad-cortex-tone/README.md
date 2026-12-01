# Quad Cortex Tone

Build native Quad Cortex signal chains and compare installed Neural DSP guitar presets against
the same recorded dry guitar. The native chain tools are available on demand. The installed artist
preset study uses a macOS LaunchAgent and is currently stopped with its queue preserved.

## Generate a chain or a Nolly X preset

Run from this project root with Python 3.12 or later. The chain example uses catalog data and writes
a Markdown report in a new temporary directory. A matching native chain uses `qc_recipes.py` and
`qc_catalog.py`. Restore the local device catalog at `reference/qc-devices.json` or set
`TONEDESK_QC_CATALOG` to its location before generating a chain. For saved KICK BACK slots, restore
the existing `reference/kick-back-presets.json` on the host as well. These inputs live with the
local ToneDesk records. `build_nolly` in `qc_recipes.py` accepts an installed Nolly X preset, an
output path, and named edits. `neural_preset.py` verifies the binary tree when reading and after the
output is written.

```sh
output=$(mktemp -d)
python3 - "$output" <<'PY'
import sys
from pathlib import Path
from qc_catalog import describe_chain
from qc_recipes import guitar_chains

target = Path(sys.argv[1]) / "chain.md"
describe_chain(target, guitar_chains("Crunch", {"gain": "medium"}, 0.1, 8.0, None))
print(target)
PY
```

Check that the report shows Brit 2203 and the Zila Fatboy cabinet. The Quad Cortex skill
in the local iCloud Skills directory provides a catalog and physical pedal lookup.

To restore the local report language and recorded hardware labels, save the original setup
template as `reference/qc-setup.local.json` and set `TONEDESK_QC_SETUP` to that file. For the
previous native workflow, add `cortex_labels` as a map from catalog names to local control names
and `observed_control_names` as a map from catalog names to arrays of observed controls. Restore
these values from the original local `qc_catalog.py`. The original `observed_mics` field remains
optional. For Docker, mount the private setup file read-only and set `TONEDESK_QC_SETUP` to its
mounted path.

## Build the hardware helpers

Run `./build-helpers.command` from this project on macOS with Apple command-line tools.
`cortex-driver.swift` builds `.build/cortex-driver` for Cortex Control. `qc-recall.m` builds
`.build/qc-recall` for MIDI. `qc_control.py` handles report validation and application from the
arrangement tone-set CLI. ToneDesk uses the same driver source and builds its own model-list
interaction through its existing `quad-cortex/build-helpers.command` launcher.
The helper build accepts a custom output directory as its first
argument. Both binaries compiled locally. Hardware verification requires the intended connected
device, preset slots, and routing.

## Measure guitar presets

See the [artist preset study runbook](neural-preset-lab/README.md) for the workers, Audio Unit
host, the Logic comparison project builders, and the installed service and recovery paths.
The one-preset baseline and knob runs completed in a temporary directory, and both Logic
builders validated two local AU tracks. Before service cutover, validate resume behavior on an
isolated copy of the run state. A comparison with the connected Quad Cortex remains open.

## Docker catalog and preset codec

```sh
docker build -t quad-cortex-tone:local .
docker run --rm --network none \
  --mount type=bind,src=/absolute/path/to/qc-devices.json,dst=/inputs/qc-devices.json,readonly \
  -e TONEDESK_QC_CATALOG=/inputs/qc-devices.json quad-cortex-tone:local
```

The default command prints the device catalog count from the mounted file. For a preset conversion, mount the input
template read-only and mount a separate output directory. Call `qc_recipes.build_nolly` with
explicit paths using the image's Python entry point. Chain planning and the binary codec run in
Linux. To run the saved KICK BACK slot recipe in the container, also mount
`kick-back-presets.json` read-only at `/app/reference/kick-back-presets.json`. The native helpers,
hardware recall, Logic, and the Neural DSP Audio Unit worker run on the Mac. Pass preset files to the host when applying them to a device.


## Local learning and monitoring

Use completed Neural DSP receipts and existing repeats to measure unseen control changes. Validate device claims with an independent hardware reamp.
The Neural DSP LaunchAgent reports execution separately from preset receipts. The [music dashboard](http://127.0.0.1:3000/d/music-projects) shows the observation scope.
See the [local evaluation plan](</Users/elsholtzia/Projects/Project Index/Projects/music-local-learning.md>) for the acceptance criteria.
