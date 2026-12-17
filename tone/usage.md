# MiniFreak CLI reference

Inspect installed MiniFreak V presets, compare controlled renders, and build editable tone drafts.
The tools read the local Arturia library and write generated files to a separate output directory.

## Setup

Run from `tone/` with macOS, Python 3.12, uv, and an installed and activated Arturia MiniFreak V VST3.
Initial parser validation used MiniFreak V 4.0.2.6369 and Pedalboard 0.9.22.
The December 3 reload accuracy experiment used MiniFreak V 5.1.2.6282 and Pedalboard 0.9.22.
Other plugin versions need separate validation.

```sh
uv sync --locked --python 3.12
uv run python -m minifreak_lab --help
uv run python -m minifreak_lab inspect Nioukoto
uv run python -m minifreak_lab build recipes/warm-pad.json --out outputs/my-pad
```

Use a new output path for each build. The draft includes a VST3 state, a WAV preview, and a report
with the source hash, requested changes, and reload checks. Recipe values are normalized preset
values from 0 to 1. Listening approval is a separate step.

For file inspection, `minifreak_lab.presets.read_preset` reads native Arturia files and native
state in compatible VST3 presets. `minifreak_lab.match_midi.read_midi` reads Standard MIDI Files.
These two readers work with the Python standard library.

## Match a recorded phrase

```sh
uv run python -m minifreak_lab.matcher reference.wav performance.mid \
  /external/minifreak-matches/my-tone \
  --cache /external/minifreak-matches/cache
```

Use a mono or stereo WAV containing one synth part and the MIDI performance that produced it.
The WAV must start at MIDI time zero, including any initial silence. Leave some audio after the
final note release. The matcher follows the WAV's length by default. To score a shorter horizon,
use `--tail-seconds` to set the time after the MIDI end. Shorten the MIDI clip's ending silence if
its end marker is later than the WAV. WAVs at other rates are resampled to 48 kHz for scoring.
MIDI tempo changes determine event timing. The offline host cannot send the DAW's transport tempo
to MiniFreak's tempo-synced effects or sequencers.

The default search samples up to 48 installed factory presets across categories. Use repeated
`--preset` options or `--factory-list` with a JSON array of names or paths to freeze the subset.
The score compares attack, release, residual tail, stereo image, and three spectral resolutions
on the same timeline. Lower scores indicate closer measurements. Gain differences are removed
for scoring. A mono recording omits the stereo component. Silent and full-scale renders
are excluded, and presets that require external audio are listed separately.

Factory retrieval defaults to the original score. For a mixed or residual-heavy reference,
pass `--factory-ranking shared` to order the shortlist by 50% original score and 50%
spectral similarity weighted by shared activity (the smaller of both frame levels).
This reduces unrelated energy during quiet candidate frames. The 2026-12-03 held-out
mixed benchmark improved, but clean and separated top-1 retrieval did not consistently
improve, so this is an explicit option rather than a default change. The manifest records
`ranking_score` and `factory_ranking`; fine search, original `score`, its components and
reload validation remain unchanged.

The separated-reference experimental ranker is an explicit option. The historical
216-query test (72 presets) tied the baseline in top-1 retrieval (173/216);
top-5 195 to 197 and seed MAE 0.20840 to 0.19859 are not distinguishable
from no change. The paired re-audit found 11 top-1 gains and 11 losses, but a separate
saved-column discrepancy is unresolved. The default-change gate failed. Pass the raw `synth.wav`
as the reference and provide all nine other model outputs (the same native sample rate,
stereo channels, sample count, timeline, and unchanged relative gains). Native Mega53
44.1 kHz WAVs can be supplied directly; the matcher resamples all ten to the 48 kHz
scoring rate through the same loader used in the benchmark. Input copies retain their
original bytes and hashes. The JSON map uses paths relative
to its own directory or absolute WAV paths:

```json
{
  "keys": "keys.wav",
  "digital-piano": "digital-piano.wav",
  "piano": "piano.wav",
  "organ": "organ.wav",
  "bass": "bass.wav",
  "brass": "brass.wav",
  "strings": "strings.wav",
  "bowed_strings": "bowed_strings.wav",
  "bells": "bells.wav"
}
```

```sh
uv run python -m minifreak_lab.matcher synth.wav performance.mid \
  /external/minifreak-matches/separated-tone \
  --cache /external/minifreak-matches/cache \
  --factory-ranking separated --stem-map stems.json
```

The frozen weights score all usable factory candidates jointly with per-query median/IQR
scaling. The relative `ranking_score` may be negative; lower scores rank first. It uses
candidate-specific factory category routes, compatible stem scores and bleed-robust
spectral/envelope features. Uncataloged candidates use the synth route. None of these
features use a target label. The manifest records the configuration hash, source stem
hashes, category and feature components, and copies the aligned stems for review.
The original synth reference is still used for parameter refinement, A/B reload
validation and blind audition. The input stems are read-only; this option does not
run or modify source separation. Do not use it with individual unrelated WAVs.

- `shortlist/` contains up to three raw WAVs from the closest usable candidates. If one or two
  survive, the existing candidates and verified A/B are saved with status `partial_shortlist`.
- `A.vstpreset` is the closest factory preset. The default `full` search renders changes to the
  engine, coarse and fine pitch, and level of each oscillator. It alternates slots and gives
  some priority to engines heard in higher-ranked factory renders. A probe can raise a muted
  oscillator's level to measure the proposed change.
- `B.vstpreset` retains the best measured patch. The search reserves trials for cutoff,
  resonance, the amp envelope, and available wet/time controls of one active effect. Mute probes
  select the effect. The saved patch keeps the effect's slot, algorithm, and mode. Use
  `--search-mode filter` to run the earlier filter, envelope, and FX search with the same budget.
- `--search-mode adaptive` opts in to the sensitivity-guided parameter refinement measured
  on the independent edited-preset benchmark. It screens actual legal settings across
  oscillator shapes/types, filter and ADSR, fixed LFO destinations/rates/waves, unison,
  and active effect controls. A score floor from independent seed reopens and two fresh
  reopens of each shortlisted finalist guard against stochastic candidate selection.
  The default adaptive budget is 72 probes. The existing factory score, serialized render
  cache and A/B reload gate are unchanged. The tuning receipt records the distinct balanced
  objective, per-axis sensitivity, trial outcomes, repeat floor, fresh finalist scores and
  selected edits. Its objective scores are not directly comparable to the legacy tuning score.
- `--max-trials 24` is the default bound on B probes and tuning trials in full/filter mode,
  including failed and cached attempts. Adaptive uses 72 unless overridden. Factory ranking,
  adaptive confirmation reopens (up to eight), and the 18 A/B verification renders are
  separate from the probe budget. Explicit `--max-trials 0` retains the retrieved preset.
  The default search and ranking remain unchanged without the opt-in flag.
- `A.wav` and `B.wav` are raw float WAVs from fresh preset reloads. The settings JSONs retain
  the normalized readback and requested edits. Every factory and tuning score uses audio from
  a fresh instance opened from the corresponding saved preset bytes. `reloads/` contains
  the search WAV and additional fresh reloads. A/B verification adds four uncached renders to
  each search candidate before saving and five fresh reloads afterward, for 18 additional
  renders. It averages the 10 timbre distances within each group of five, then averages those
  two means. The gap is the mean of the 25 distances between groups minus that within-group
  average. The gap passes at or below the greater of 0.005 and half the within-group average.
  The score can miss small sound changes in presets that vary a lot between renders. Every
  render's settings are still checked. Each reload's raw RMS is compared to the median pre-save
  RMS in dB. The allowed difference is the greater of 0.1 dB and 1.25 times the largest
  within-group RMS difference. The group RMS gap is the mean of the 25 absolute cross-group
  dB differences minus the mean of the 20 absolute within-group dB differences. It must not
  exceed max(0.1 dB, min(1.25 × mean within, 3 × median within)). The median cap prevents a
  large outlier from inflating the gap limit. The manifest records the new
  `reload_rms_db_gap` and `reload_rms_db_gap_limit` and retains the two median-shift diagnostics
  for comparison with earlier runs. Small level changes can be missed in presets that vary a
  lot. The manifest records the four extra pre-save renders without saving their WAVs.
- Verification repeats report and check `raw_peak` over every rendered sample, including an
  extra frame at the end. Distances and RMS use the aligned timeline. Search candidates,
  including `pre_save`, and the reference's `raw_peak` report the aligned peak. The reference's
  `original_peak` covers the entire input file before resampling or alignment.
- `blind/01.wav` is the reference. `blind/02.wav` and `blind/03.wav` are shuffled A/B copies
  matched by RMS for listening. The answer key is beside the folder. Use `--blind-seed` to
  reproduce the shuffle across runs.
- `manifest.json` records input and preset hashes, trial edits and outcomes, scores, settings
  bounds, skipped presets, render counts, and timing. Format `minifreak-lab.match.v2` records
  `reload_distance_gap` and `reload_distance_gap_limit` in place of the v1 distance limit.
  Verification counts and render time include each render attempt even if a later file write
  fails. Verification render time excludes file writes and feature measurement.
  The comparison reports insufficient evidence of improvement when B stays at the baseline,
  A/B reload ranges overlap, or reload validation fails.

The previous median-shift gate occasionally rejected Celestial despite matching settings and
timbre. A December 3 experiment confirmed order-dependent modulation variation: neutralizing
six active modulation-matrix depths in a test copy reduced the five-take RMS range from
1.248 dB to 0.000026 dB. The original sound and modulation are unchanged.

On a held-out stratified sample of 96 saved states, two produced silence and 94 were usable.
Both rules passed all 94 ordered unchanged groups and rejected all 94 deliberate six-step
volume changes. Across all 23,688 five-versus-five partitions of the real unchanged renders,
the RMS false-rejection rate fell from 0.637% to 0.380%. All 23,688 comparisons of alternative
real unchanged baseline groups against the real edited groups still rejected the change.
The partitions overlap and do not estimate an independent production failure rate. Simulated
3 dB group-drop misses fell from 2.508% to 2.343%; 6 dB group misses stayed at 0.080%.
An isolated 6 dB quiet reload remains nearly undetectable (99.747% to 99.949% simulated
misses), and two unchanged partitions of one preset newly failed. The exact earlier Celestial
ordered failure was not reproduced. The measured improvement is a reduction in partition
sensitivity, not a proven reduction in the observed ordered failure rate.

The [re-audit](../docs/accuracy-claims-corrections.md#pr-42) found all false failures
on 34 variable presets (151 to 90 / 8,568 partitions), with five accounting for 54 of the
61 removed failures. Four live rechecks passed unchanged reloads and detected roughly
6 dB volume edits under both rules; none reproduced a false failure, so only the
partition recompute supports the reduction.

Use a new output directory when repeating a run. The reusable local cache keys raw renders by
preset hash, edits, MIDI hash, plugin build, renderer revision, and render settings. The matcher
reuses those renders and still validates both delivered presets on fresh plugin instances.

## Regenerate the local library

```sh
uv run python -m minifreak_lab.audit --out outputs/factory-audit-2026-11-09
uv run python -m minifreak_lab.exchange convert \
  --audit outputs/factory-audit-2026-11-09 \
  --out outputs/readable-library-2026-11-09
uv run python -m minifreak_lab.space build \
  outputs/readable-library-2026-11-09 --out outputs/preset-map-2026-11-09
```

The audit validates the factory presets against the installed plugin. The converter produces
editable JSON with local template references. The map compares settings and opens locally in a
browser. See the [audit record](documentation/factory-audit-2026-11-09.md) and the
[JSON and distance guide](documentation/readable-presets-and-distances.md).

## Live MIDI to MiniFreak V standalone

`minifreak_lab.live_midi` creates a CoreMIDI virtual source named `Music Lab MIDI` through
ctypes (no new dependency, no Audio MIDI Setup step) and sends one message. The source exists
only while the command runs, so it waits `--settle` seconds before sending. Channels are 1-16.

```sh
uv run --locked python -m minifreak_lab.live_midi cc 1 127
uv run --locked python -m minifreak_lab.live_midi --channel 2 pc 5
uv run --locked python -m minifreak_lab.live_midi note 60 --velocity 100 --duration 1
```

The standalone does not listen yet. The 2026-12-17 check launched it in the background with
`orca computer launch-app`, sent a mod wheel CC, a note and a program change, and compared
background screenshots: nothing changed, also when the source existed before launch.
`/Library/Arturia/MiniFreak V/tmp/standalone.pref` has no MIDI input entry. Until the owner
enables `Music Lab MIDI` once in the standalone's Audio MIDI Settings, treat the route as
unverified. Launching the app brings it to the front by itself.

## Validation

Use the [component verification commands](README.md#verify). The integration suite uses the
installed Arturia library and plugin. See [validation history](documentation/validation.md)
for the scope of each check.

## Repository contents

Keep proprietary factory presets, Arturia parameter resources, generated WAV and preset files,
and local environments outside Git. Store generated files under `outputs/`.

See the [learning guide](documentation/learning-guide.md) for listening exercises and the
[automation research notes](documentation/automation-research.md) for the boundaries of the public MIDI
and preset-management interfaces.

## Quad Cortex

### Setup and offline commands

Run from `tone/` with Python 3.12. The Python tools use only the standard library and
the bundled catalog (the 2026-11-18 archive). Its 632 device entries include official
device data; 503 carry fields matched from a private spreadsheet. The native helper
build requires macOS and Xcode command-line tools.

```sh
./quad_cortex/build-helpers.command
python3.12 -m quad_cortex.qc_control --help
python3.12 -m quad_cortex.qc_control plan outputs/qc-crunch --name Crunch --gain medium
./quad_cortex/.build/cortex-driver --help
./quad_cortex/.build/cortex-driver --validate outputs/qc-crunch/Generation.json \
  --safety-protocol user-save-v1 --slot 7H --verify-via 7G
./quad_cortex/.build/qc-recall --help
./quad_cortex/.build/qc-recall 7H --bank-scheme standard-8 --validate
```

Use a fresh output directory when planning. The planner writes `Generation.json` and
`Quad Cortex Settings.md`. The settings are proposed knob positions, not verified native
parameter ranges. The original `qc_recipes.guitar_chains` function accepts explicit
tone directions, audio features, and an optional song profile. For Nolly X plugin presets,
`qc_recipes.build_nolly` uses the shared `neural_preset.py` codec instead of copying it.

The native driver checks report structure, explicit slot arguments, minimum four-character
device names, and whether the one-decimal wire value fits the readback tolerance before
opening the app. `--validate` checks apply readiness offline; it does not apply the report
or prove the UI mode or occupancy. The driver requires the exact
`--safety-protocol user-save-v1` option; rebuild both helpers before applying. Older automatic-save binaries reject
this protocol and must not be used with the former protocol.
The recall helper `--validate` prints the generated
MIDI packet's group, setlist, program and scene values using the same packet-building
path as real recall, without creating a MIDI client. To validate a saved driver JSON
result independently, use:

```sh
python3.12 -m quad_cortex.qc_control validate-result OUTPUT/Generation.json DRIVER-RESULT.json
```

Pass `--exit-code` with the original driver process exit code if it was nonzero.
This validates the result structure and reported settings, not audio or hardware independently.

### Local data

The default catalog and English setup template are in `quad_cortex/reference/qc-devices.json`
and `quad_cortex/qc-setup.json`. The template includes previously observed control labels.
For a private local template, set `QC_SETUP` to its absolute path (for example
`quad_cortex/qc-setup.local.json`). To use a different catalog, set `QC_CATALOG` to a file
with the same structure. A private historical KICK BACK preset record is used only when its
song profile is supplied without tone overrides. Set `QC_SAVED_PRESETS` to the local JSON or
place it at `quad_cortex/local-data/kick-back-presets.json`. The historical record is
available at `projects/quad-cortex-tone/reference/kick-back-presets.json` in the pre-compaction
Git tag. Do not treat the record as proof of the currently installed presets. Keep these
local overrides untracked.

### Hardware operations

Only run the following when the user specifies the exact destination and verification
slots. The examples are placeholders, not permission to use those slots.
Use the standard eight-slot bank scheme only. In My Presets, group 0, standard 7A
is PC 48 (zero-based); in four-slot top-row PRESET Hybrid it is displayed as 13A.
Hybrid 7A instead identifies PC 24 (standard 4A). Both physical addresses are protected
conservatively: standard 4A and 7A require the literal `--allow-reference 7A` flag,
whether a destination or verification slot. The flag does not choose a slot by itself
or bypass the empty-slot requirement. Banks 1–6 are refused unless each affected bank is
explicitly permitted with
`--allow-bank N` (repeat for distinct protected banks). This includes the verification slot.
Standard 4A requires both `--allow-bank 4` and `--allow-reference 7A`.
Hybrid, unknown and ambiguous bank layouts are unsupported. See the [Cortex Control 1.2 manual, pp. 29–31](https://downloads.neuraldsp.com/file/cortex-control-installers/v_1.2.0/Cortex%20Control%20v1.2.0.pdf).
The driver and recall helper share an exclusive lock; do not operate another device tool
or change the app while a command is running.

The native apply path requires the connected USB Quad Cortex, Cortex Control, Accessibility,
Screen Recording, and input-posting permission on macOS. It targets My Presets with MIDI
channel 1 and expects a blank preset with In 1 to Multi Out. Connect exactly one online
Quad Cortex MIDI destination. After a USB reconnect, two
online destinations with the same name were observed. The helpers refuse ambiguity by default
and report candidates by name and UID if the destination cannot be identified. Only use
`--midi-uid UID` after independently identifying the correct online endpoint. An explicit
UID selects only among endpoints whose exact display name is Quad Cortex; custom MIDI
names and other destinations are not supported. An unreadable endpoint name or ambiguous
identity still refuses selection. Unrelated valid port names (including long ones) do not
affect selection. The connection check and sender share the same selector.
Disable Ignore duplicate PC in the device MIDI settings to permit verified recall across banks. Use `--permissions` to inspect permissions, `--request-permissions`
to request them, and `--preflight` (optionally `--midi-uid UID`) to check the connected app. `--snapshot` prints the
accessibility tree and `--ocr` prints recognized window text; neither saves a preset.

```sh
python3.12 -m quad_cortex.qc_control apply OUTPUT \
  --driver quad_cortex/.build/cortex-driver --slot 7H --verify-via 7G
```

Repeat `--slot` once per report asset, in report order. All slots must be distinct.
The default apply prepares only the first asset, leaving any remaining assets untouched.
Use one-asset reports for separate manual saves. The verification slot must be different
from every destination and should be a known saved preset.
The single-use flags `--driver`, `--verify-via`, `--allow-reference`, and
`--midi-uid` cannot be repeated or abbreviated. The driver requires exactly the 32 bank
buttons and eight distinct A–H slot identifiers from a single fully displayed bank before
each PC. It requires independent vacancy evidence before recall and editing, then requires
the exact selected vacant slot, My Presets and the focused new name before handoff.

The read-only supervised Cortex Control 4.1.0 investigation on 2026-12-02 calibrated
exactly two window sizes: 1308 × 960 and 1305 × 958 points. The latter is the
monitor-off layout. Other window sizes stop native apply; read-only calibration
remains available. The archived evidence is at
`/external/music/repository-backups/qc-save-as-20261202/` (`findings.md`,
`ax-frames-open.txt`, `ax-frames-7h-selected.txt`, and `frames-*.png`).
The Save As dialog has plain AX text pairs, not selected AX rows. Its header slot is the
current preset, not the chosen save destination. The driver checks live AX text frame
geometry against the measured layout, including the overlapping 50-point label and
621-point (1308 × 960) or 619-point (1305 × 958) name frames. The visible row starts at the label's left edge and ends 10 points
before the name frame's right edge. It checks the unobscured central text region inside
each relevant frame, excluding the border and overlapping columns.

Vacancy requires the exact AX name `Unsaved` and independent pixel evidence: the peak
8-bit sRGB brightness of both the label and name must be 146–152 (observed 149) and
within two levels of each other, with at least three near-neutral peak-range pixels
in each. Independent gray glyph pixels must also occur after the label frame's right edge,
inside the measured name glyph region (not in the overlapping label or trailing icons).
Every pixel in the wider name area is checked; any brighter pixel, including saved-name brightness
(observed 205), fails. A saved preset literally named `Unsaved` was not tested on
hardware. Selection requires a continuous green border along all four straight edges
inside the target row only. Green means G ≥ 140, G − R ≥ 65, G − B ≥ 65; the lower
green threshold includes the antialiased right edge observed at G=141.
No green is allowed in another displayed row. My Presets requires its exact OCR name
with green text in the measured setlist row and no other selected setlist.
Save As clicks recheck the exact window, dialog, clicked element and current row
identity after pointer movement, followed by the last hit-test and foreground check
immediately before mouse down. These checks must complete within 200 ms. Every row
click is independently verified; one retry is allowed only when the exact dialog and
name field, vacant slot evidence, unselected rows and complete panel pixels remain
unchanged. The retry repeats the full guarded click and verification. Cancel uses the
center of the live AX Cancel frame and the same guarded pointer click, not AX press.
The driver waits for the preset browser's distinct bank and slot layout without the
Save As controls. Escape intentionally closes that browser, not Save As. Both Escape
events require complete AX reads, 32 non-overlapping bank buttons in their grid,
the browser sidebar labels (Search, Recent, Favorites, PRESETS and My Presets),
a fresh matching sidebar image, the same focused window ID and frame, and a final
foreground check within 200 ms. Screen capture and its cached filter are bound
to the AX window's system window ID; ambiguous same-frame windows are rejected.
The only unreadable AX node that may be omitted is the final direct window child
after the calibrated native title-bar controls, and only when its AXRole read returns
illegal argument or invalid element. Its other attributes must show no title, value,
nonzero frame or children. A dead node within or between panel elements, any remaining
control evidence, or any unexpected read error stops the operation.
Only the observed trailing placeholder and calibrated title-bar order are supported;
other AX shapes, multiple or nested dead nodes, and uncalibrated layouts are not
recovered or inferred. The archived probe is not independent proof of live AXRole
failure or of future app behavior.
Before handoff, after OCR and AX
checks, the driver captures a fresh image, requires the whole setlist/slot panel to
match, and checks vacancy, border, neighbors and current AX focus again. Capture
latency and all post-capture checks must fit within 200 ms on a monotonic clock.
The Save button identity and frame and the name-field value are checked across
capture and OCR. Any unexpected version, window size, frame, color, selection, or unreadable evidence
stops before handoff. A failed check can leave the Save As dialog open; close it manually.
On a full pass, the driver leaves the selected slot and entered name in the open
Save As dialog without posting Return. Check the slot, name, and vacancy yourself
and save manually. The 200 ms checks cover the handoff only, not your later input.

For a read-only calibration receipt, open Save As manually in the foreground and run
`cortex-driver --calibrate NEW_DIRECTORY`. It reads the AX elements and writes
`frames.json` (window-relative AX frames) and `dialog.png` without input, recall or saving.
The output directory must not exist. With a calibration receipt and screen-coordinate
`dialog-axdump.txt`, `browser-axdump.txt`, and `after-cancel.png`, run
`cortex-driver --replay-calibration DIRECTORY` offline. It exercises the production layout,
pixel and OCR checks, names the first failing check, and reports each row's evidence.
The replay cannot establish live AX identity, focus, MIDI connection, capture freshness or
safe input posting. Native save/reload has not yet been tested; perform
the first save only under supervision into a confirmed empty slot in bank 7 or later.
The wrapper records `ready_for_user_save` with the prepared slot and name in
`native_qc.pending_preset`, prints the handoff, and exits successfully.
The preset is neither saved nor verified by this receipt; `hardware_verified` remains
false until a separate verified readback. The default apply does not run that readback,
and the CLI does not yet expose a separate readback command.
Reports with prior ready, saved, pending or uncertain results cannot be reapplied;
reconcile them without erasing the earlier receipts.
The wrapper holds the persistent sibling `.Generation.json.qc.lock` file exclusively
from report inspection through result replacement. It passes the locked descriptor to the
driver, which verifies the lock inode before reading the report. The direct driver also
acquires the same report lock before reading. A concurrent apply fails immediately;
do not delete the lock file while an operation might be running.
The driver can also be called directly using
`--report OUTPUT/Generation.json --safety-protocol user-save-v1 --slot SLOT --verify-via SLOT`;
it prints its result JSON.

For preset recall alone, use the MIDI helper with the exact My Presets slot and optionally
a scene (A–H). This requires the device but not Cortex Control. Since the helper cannot
read the bank display mode, the caller must confirm the actual standard eight-slot
scheme and state it explicitly as `--bank-scheme standard-8`. Never use this assertion
in PRESET Hybrid or when the mode is unknown. For example:

```sh
./quad_cortex/.build/qc-recall 7H --bank-scheme standard-8
./quad_cortex/.build/qc-recall 7H --bank-scheme standard-8 --scene C
```

The MIDI helper sends bank select, program change, and optional scene CC 43 in order
([Neural DSP MIDI reference](https://neuraldsp.com/manual/quad-cortex)).
It cannot confirm the device readback. In the supervised 2026-12-02 test, a one-off
sender loaded 7C with PC 50, and selected scene H in 7B with PC 49 and CC43=7 in the same
packet. The updated helper's live endpoint choice, empty-slot selection, save, and reload
still need real-device validation. Check the selected preset,
scene and output level manually. Do not use the protected reference for an initial test.
