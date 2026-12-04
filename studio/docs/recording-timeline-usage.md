# Usage and file interface

Install Python 3.11 or later and uv, then run from `studio/`.

```sh
(
  export UV_PROJECT_ENVIRONMENT="$PWD/environments/timeline"
  uv sync --locked --no-default-groups &&
    uv run --locked --no-default-groups python -m recording_timeline outputs/example \
      --title "Example recording" --input /absolute/path/to/reference.wav \
      --start 1.3 --end 4.8 --bpm 120 --meter 4 --first-downbeat 0 --steps-per-beat 4
)
```

Trim arguments use seconds on the original. The manual downbeat and all timeline fields use
seconds on the prepared audio. Omit the BPM or downbeat to retain the existing automatic
candidates and uncertainty. Supplying both trim limits records a caller-selected boundary.
Trim bounds align to source samples, and the manifest retains the requested bounds.
Boundary selection does not imply listening review. To declare changing quarter-note meters,
exact beat timestamps or swing, see [the meter map](../README.md#declared-meter-changes-and-swing)
and pass `--meter-map` with a JSON file. Preparation retains the original -4 dB gain,
44.1 kHz stereo FLAC, and whole-file validity checks.

### Live recording clock

For a live mix, pass `--live-grid auto` (the song agent does this for new
`--kind live` runs). The normal recording-timeline command and Studio's studio
recording route keep their earlier estimator. Explicit BPM or first-downbeat
overrides always retain the earlier manual-clock behavior.

```sh
python -m recording_timeline outputs/live --title "Live recording" \
  --input /absolute/path/to/live.flac --steps-per-beat 4 --live-grid auto
python -S -m stem_analysis inspect-timeline outputs/live/manifest.json
```

The optional Beat This 1.1.0 runtime uses the pinned local
`models/transcription/beat_this-final0.ckpt` on CPU. Install it separately
from Studio, Music Copy and MSST, or point `MCOPY_BEAT_PYTHON` at an already
installed compatible interpreter. Do not sync or install into those protected
environments. For a new standalone runtime, choose an unused path (the normal
auto-discovery location is `$MCOPY_ASSETS_ROOT/environments/beat-tracking`):

```sh
uv venv --python 3.12 /path/to/beat-runtime
uv pip install --python /path/to/beat-runtime/bin/python 'beat-this==1.1.0' scipy soundfile
export MCOPY_BEAT_PYTHON=/path/to/beat-runtime/bin/python
```

Auto uses the model when its runtime and checkpoint are installed; otherwise,
or when the estimated beat/downbeat sequence does not support the requested
meter, it attempts the robust multiband onset tracker. Model candidates
also abstain if any individual beat interval exceeds 15 seconds (4 BPM),
preventing a missed phrase break from overflowing the MIDI tempo field. Both are candidates.
If the robust tracker abstains, the predecessor estimator remains available,
including the explicitly labeled 120 BPM fallback display grid. The model
only runs with an existing local checkpoint of the validated SHA-256; an
explicit runtime configuration or a worker error is not silently ignored.
Use `--live-grid onset` to select the model-free tracker, or
`--live-grid beat-this` to require coherent model beat evidence instead of
falling back. The requested meter is retained; this is not automatic meter
inference.

The live clock stores `tempo_source: "beat-this"` or `"live-onset"` for
an admitted estimate. It retains individual observed beat intervals for
quantization and uses the median interval to report a candidate nominal BPM.
The model's meter agreement, when present, is not a calibrated confidence.
Downbeat and pickup placement remain unverified candidates. Long lead-ins
are split into consumable bars; uncovered trailing time is extrapolated from
the final local beat interval. Synthetic boundary and extrapolated beats are
not additional observed beat evidence.
A legacy `"fallback"` source remains an unconfirmed musical tempo.
The source, prepared audio samples, FLAC hash and trim offsets are unchanged.
See [live grid evaluation](../research/live-grid.md) for the measured scope.

For a selected YouTube video, add `--extra youtube` to both uv commands in the subshell and
replace `--input` with `--url`. The saved download is kept as `download.wav`.
Attach a provenance URL to a local file with `--source-url`.
Music Copy also accepts an explicit local recording or YouTube URL.
For the legacy ten-second RMS and spectral-centroid measurements and librosa beat
candidates, add `--extra measurements` to both uv commands in the subshell and pass
`--legacy-measurements` to the timeline command. The result is `measurements.json`, separate
from the primary clock.

For an existing Music Copy or separation run, pass its prepared FLAC as `--input` and its
`source.json` as `--prepared-source`. The FLAC is copied byte for byte after its hash and
recorded format have been checked. Its original trim offset is retained. This mode rejects
new trim arguments. When no original file SHA-256 was recorded, the prepared audio hash is
used for identity with `identity_basis: "prepared-sha256"`.

Full-song section candidates use beat-synchronous spectral novelty, recurring passages and
functional role cues. The boundaries use the existing bar clock. For supporting phrase
similarity and recurring-hook analysis, pass the matching Studio `source.json` with
`--section-evidence`. The file must identify the same prepared audio and include the same
bar and subdivision clock. Its phrase evidence changes the timeline revision.
See the [section benchmark](../research/structure-accuracy.md) for the validated scope.

## Manifest v1

- `recording_id` identifies the original file by SHA-256 when it is known. Keep this separate
  from `audio.sha256`, which identifies the prepared FLAC.
- `source` stores the version and URL when available, identity basis, gain, original duration
  when known, actual start and end on the original clock, and saved boundary evidence.
- `audio` stores the relative file path, SHA-256, duration, sample rate, channels, and frame count.
- `timeline` stores `coordinate_system: "prepared-audio-seconds"`, tempo and its source and
  candidates, meter, downbeat evidence, and the bars and section candidates. Each bar has
  its beat and subdivision starts. Add `source.trim_offset_seconds` to convert a prepared
  timestamp to the original timeline. A declared map optionally appears in
  `timeline.meter_map`. Affected bars carry `beats_per_bar` (quarter-note numerator) and/or
  `swing` (long-eighth fraction). Explicit beat-time maps also mark the bars
  `beat_clock: "declared"`, preserving musical MIDI tick positions even when no meter
  change is given. The recording endpoint closes the final authored beat.
  When the meter and swing fields are absent, the top-level meter and
  straight subdivisions apply. Bar IDs and cell starts remain the authoritative rendered clock.
- A spectral section candidate can contain `evidence.repeat_group`,
  `evidence.functional_label` and `evidence.functional_model_sha256`. The repeat group
  identifies related passages within the recording. A null role is unconfirmed, and all
  named roles and repeat groups require review. Earlier manifests and the short-passage
  estimator can omit these evidence fields.
- A spectral timeline also records `key_sections`, the prior activity/phrase section
  bar ranges used by the existing regional key estimator. These ranges cover the same
  bar clock and keep key-signature decisions independent of the new rehearsal boundaries.
  Earlier timelines use their published sections for regional key windows.
- `timeline_revision` is SHA-256 of the UTF-8 timeline object serialized with sorted keys,
  separators `(",", ":")`, literal Unicode, and no non-finite numbers.
- The bundle can be relocated as a directory. A consumer checks the relative path, audio
  SHA-256 and timeline revision before using it.

From `studio/`, verify the bundle with Python 3.11 or later.
See [stem analysis](stem-bundles.md#inspect-a-recording-timeline) for validation details.

```sh
python -S -m stem_analysis inspect-timeline /absolute/path/to/bundle/manifest.json
```

## Extraction provenance

The source is nonpapfif/rearrange commit
`693dbce80b3fcbf0f94db1ff35622c703ea908da`. Audio preparation comes from
`musiccopy/workflow.py`, the legacy measurements from `musiccopy/transcription/audio_worker.py`,
and the timing and section algorithms from `acoustic/rhythm.py`, `acoustic/features.py`,
`acoustic/structure.py`, and `acoustic/section_features.py`. No code was removed from that
checkout. The independent bundle command does not load the separation or note-transcription models;
only the explicit live clock option can invoke the optional CPU beat tracker.
