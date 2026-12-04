# audio-transcription

Estimate notes and playing technique from aligned recordings. Status is on demand.
[Recording Timeline](recording-timeline.md) supplies the prepared
audio clock. [Stem analysis](stem-bundles.md) supplies the aligned
audio and machine layer map.

## Execute

Run from `studio/` with Python 3.11 or later. Stem validation uses the standard library.
The locked Studio runtime includes the DSP dependencies. To include Basic Pitch, or to use
transcription in its own environment, install `requirements-transcription.txt` with
`python -m pip install -r requirements-transcription.txt` using that environment's interpreter.
The local smoke test used Apple Silicon and Python 3.12.
Keep the complete recording and stem bundles available.

```sh
python -m audio_transcription inspect-stems /path/to/stems/manifest.json \
  --recording /path/to/recording/manifest.json

python -m audio_transcription transcribe /path/to/stems/manifest.json \
  --recording /path/to/recording/manifest.json --stem piano --stem drums \
  --method dsp --output runs/dsp-example

python -m audio_transcription transcribe /path/to/stems/manifest.json \
  --stem piano --method basic-pitch --checkpoint /path/to/nmp.onnx --output runs/basic-pitch-example
```

DSP uses the recording timeline for the note grid, percussion and voice evidence. Basic Pitch
uses an explicit, already installed checkpoint and emits unquantized pitched candidates.
It accepts a matching `--recording` to use the timeline tempo in MIDI. Without it,
MIDI uses 120 BPM to encode elapsed time. Use the exact stem IDs from `inspect-stems`.
The flag `--stem` can be repeated. [Model and pilot inventory](transcription-migration-inventory.md)
covers source versions, local checkpoints, TabCNN, Tsumugi, and MuScriptor.

For an explicitly labeled bass stem, Basic Pitch uses frame threshold 0.47, onset-peak threshold
0.70 and a ten-frame minimum. Of notes that start within 50 ms an octave multiple apart, it keeps
only the one with the highest mean activation. Bass is mostly one line, so these notes are
usually harmonic ghosts. Settings were selected on tune data only, with labels in the sounding
register. On held-out tests, onset+pitch F1 improved from 0.649 to 0.912 on 52 fresh Slakh stems
(paired 95% interval +0.231 to +0.293). It improved from 0.404 to 0.742 on 11 human IDMT bass
lines (+0.245 to +0.420). See [the bass benchmark](../research/bass-tab.md). Tsumugi bass stays opt-in.

For an isolated explicitly labeled guitar stem, Basic Pitch uses frame threshold 0.47 and onset-peak
threshold 0.70 (seven-frame minimum), instead of 0.29 and 0.52. The decoder changes only
note candidates, not stem audio. The setting was selected using the GuitarSet and Slakh guitar
tuning splits and measured on their separate test splits: GuitarSet onset+pitch F1 0.640 to
0.797 (80 human-performed recordings), Slakh guitar F1 0.643 to 0.659 (50 MIDI-rendered stems).
Guitar note admission is unchanged by the live-noise release refinement. When the
broadband ratio and stationary-floor flatness and power exceed their frozen thresholds,
a stationary-noise-suppressed
temporary waveform supplies a second, lower-frame-threshold candidate. Only matched
same-pitch releases are replaced, within 50 ms attack proximity and before the next
same-pitch attack. The admitted pitch, onset, confidence, and note count are unchanged.
On 30 GuitarSet accompaniment recordings augmented with fixed-seed synthetic noise,
composite-live onset+offset F1 improved from 0.2200 to 0.3836 (paired 95% interval +0.0962 to +0.2309), with identical
onset F1. All 30 paired clean clips, 80 prior clean GuitarSet clips, and 50 clean Slakh
guitar clips (including 30 electric-guitar programs) retain the master notes exactly.
The stationary-floor guard was selected using separate tuning audio to reject clean
distorted harmonics. Studio's regional key evidence uses the original admitted
guitar spans, not the revised releases; the arrangement still uses the refined spans.
This is a noise-evidence heuristic, not a live-venue classifier.

The [re-audit](../../docs/accuracy-claims-corrections.md#pr-58) found that the guard
was finalized after inspection of test/clean scores. The room-only condition changed no items;
clap-like bursts and babble did not activate the guard. Real live-noise performance is unverified.
The input recording and delivered stems are never rewritten. See the
[live-condition benchmark](../research/live-transcription.md).
The original PR #40 guitar test split is held out from local threshold selection, not from
Basic Pitch training. The PR #58 guard evaluation additionally has the reuse issue above.
The [Basic Pitch paper](https://arxiv.org/abs/2203.09893), Table 1, reports a 90% GuitarSet
training split (exact membership unpublished); 54/80 local test items share tuning lead
sheets. Slakh test overlap with training is unresolved. The
[re-audit](../../docs/accuracy-claims-corrections.md#pr-40) also found that the guitar
threshold gain transfers to four new synthetic guitar clips.
For guitar in a verified SW Fixed separation bundle with the evaluated model hash,
use a separate onset-led decoder. Its frame threshold is 0.38, onset-peak threshold 0.70,
minimum four frames, and release after two consecutive below-threshold frames.
Strong residual legato activity is retained, and each candidate is anchored to a nearby
pitch-specific attack within seven frames without crossing the previous same-pitch release.
Pass the verified bundle to Studio using `--stem-bundle /path/to/manifest.json` instead
of individual `--stem` arguments. The song agent does this automatically. The bundle
must match the recording; the guitar output hash is checked again after import and
on reanalysis. A verified version-1 live-video ensemble uses the same policy only
for a guitar output explicitly routed to the evaluated SW component. The ensemble
identity, component identity and output label must agree. The historical SW native
receipt remains valid; on another configured assets root the native receipt must
match the locally resolved registry and the path-independent model settings and
asset-content fingerprint must match the evaluated model. Unknown or unprovable
producer identities are not promoted. Ordinary supplied stems, even with aligned
accompaniment, and outputs of unevaluated separators use the legacy guitar admission policy. Both admission
policies feed the same live-noise release refinement; Studio captures admitted spans
before refining releases, so a release-only change cannot change regional key evidence.
The frozen human Guitar-TECHS/MUSDB controlled mixtures improved separated guitar
onset+pitch F1 from 0.444 to 0.671 on 26 recordings (paired composition bootstrap
95% improvement interval +0.174 to +0.287); onset+offset F1 rose from 0.262 to 0.474.
The 12 official music performances alone improved onset F1 from 0.521 to 0.690 at 50 ms.
The [re-audit](../../docs/accuracy-claims-corrections.md#pr-63) found a tolerance-edge
effect: at 100 ms (Guitar-TECHS' stated timing error), the gain is +0.057 rather than +0.227.
Clean guitar also improves (0.461 to 0.733 at 50 ms), so the gain is not specific to mixing.
The backings contain bass, vocals and drums, not other harmonic instruments.
This does not assume standard tuning, filter a note solely because of a competing stem,
or change separation audio. The isolated guitar settings and non-guitar note decoders
remain unchanged. Full score accuracy, other separators, and actual concert recordings
remain unverified. See the [guitar mixture benchmark](../research/guitar-mix-notes.md).

For the recognized synth family, keep the PR #40 admission settings: frame threshold
0.20, onset-peak threshold 0.70, ten-frame minimum. These settings improved onset F1
on 32 Slakh lead/pad renders (0.168 to 0.227), but lowered raw onset F1 on eight
content-new SoundFont performances (0.838 to 0.794). With PR #47 release refinement in
both arms, the evaluated pre-#40 admission alternative (0.29/0.52/7) improves eight-clip
macro onset F1 from 0.794 to 0.841 but reduces macro onset+offset F1 from 0.360 to 0.311.
Pooled onset/offset F1 falls 0.791/0.386 to 0.774/0.310, and full 32-stem Slakh band-live
guide F1 falls 0.1795/0.0456 to 0.1462/0.0242. Keep #40 and #47 as the default;
the alternative is research-only. Neither panel validates human-played synths.
Both calibrated Basic Pitch pitch opt-ins use the original #40 admission seed;
the independent brass route remains unchanged.
See the [audit correction](../../docs/accuracy-claims-corrections.md#pr-40) and the
[Slakh regression-gate trade-off](../../docs/accuracy-suite.md).
Synth candidates additionally bridge same-pitch gaps up to 120 ms when the following entry
lacks a strong attack. A pitch-specific energy envelope then refines the release within
the recording and before the next admitted same-pitch attack. Extension beyond the
original model release is bounded to 500 ms and requires frame activity. The keyboard
decoder, score grid and physical arrangement constraints are unchanged. See the
[release evaluation](../research/synth_duration.py) for the paired Slakh benchmark.
The full Studio workflow and the raw stem CLI use the same transcription aliases:
lead-guitar, rhythm-guitar, acoustic-guitar, electric-guitar, and guitars use the guitar
settings; synth-lead, synth-pad, synthesizer and synthesiser use the synth settings.
Keyboard labels (including digital-piano, electric-piano, organ and harpsichord) are
eligible for the unchanged keyboard decoder. These aliases keep their layer IDs and
base roles. Source MIDI programs and note-based ensemble chord/key evidence follow the
transcription family as well. Lead/rhythm guitar use the native guitar fit bonus during
allocation but keep their harmony role instead of acquiring native guitar's
pulse protection. Like other guitar sources, they can still be assigned to another
playable instrument when the guitarist is occupied. Guitar articulation marks require
a realized guitar part. Keyboard and synth aliases retain the existing arrangement family
and additional-source coverage policy by default. The explicit profile option
`"share_keyboard_layers": true` enables core keyboard/synth alias classification together with
experimental layer sharing. The frozen MIDI coverage tests did not establish non-inferiority;
see the [arrangement engine](arrangement-engine.md) for its limits.
The 19-label CLI test verifies the model settings, original source IDs and roles,
source programs, and nonempty ensemble harmony on fixed model-free evidence.

The transcription-model compatibility check compares exports from the same
already-transcribed source without rerunning transcription. Allocation and score-notation
fixes can intentionally change exports when saved sources are re-rendered. A new default
audio transcription may also intentionally change its score and other
exports, including with an existing profile. An independent review confirmed identical
arrangement artifacts on a fixed source (26 non-PDF files byte-identical, 10 PDFs with
identical decoded page content), while the default six-piece audio run changed 33 of 38
exports after normalizing generated IDs and comparing PDF page content. This is the expected
effect of changed note candidates, not a renderer regression.
The historical comparison does not establish improvement on arbitrary synth recordings.
The residual `other` decoder uses frame threshold 0.15, onset-peak threshold 0.70,
and a 15-frame minimum. In Studio auto analysis, a residual note is withheld when its
pitch-specific harmonic amplitude is below one eighth of the strongest aligned guitar
or keyboard evidence. The comparison uses the transcription alias map, so equivalent
guitar and keyboard labels receive the same filter without changing layer IDs or roles.
Synth labels retain the existing behavior and are not new comparison stems.
This is a conservative leakage heuristic, not source identification.
The same 24 held-out live-like Slakh mixtures improved pooled residual exact-pitch onset
F1 from 0.095 to 0.141, with unchanged guitar/keyboard note counts and matching.
The band-live pooled pitch-class arrangement F1 improved from 0.169 to 0.209.
Explicit strings and woodwind evidence uses the sustained residual settings; brass uses
frame threshold 0.20, onset threshold 0.70, and a ten-frame minimum. Named strings
(including bowed_strings), brass and woodwind (including the wind alias) are now
eligible for Basic Pitch without changing the source identifier. In Studio auto analysis,
guitar/keyboard dominance gates use amplitude ratios 0.125 for strings/brass and 0.50
for woodwind. When several additional family stems are supplied, coincident same-pitch
notes are attributed to the stronger named candidate if the weaker named candidate is
less than half its amplitude. A named candidate with at least one quarter of the aligned
residual pitch amplitude takes precedence over the redundant residual candidate. The
attack tolerance is 100 ms, with at least half of the shorter note overlapping.
Independent same-family source identities and nonoverlapping notes are preserved.
Unknown residual content stays unknown; no automatic pad, organ, or backing-voice label
is inferred from a generic separated output.

The evaluated combined route used SW Fixed guitar/piano/other and Mega-53 bowed_strings,
brass and woodwind. With the same named stems on 24 held-out live-like Slakh excerpts,
raw pooled exact-pitch F1 improved from 0.074 to 0.150 and band-live performed pitch-class
F1 from 0.125 to 0.199, with identical core matching. The combined route is optional;
the simpler residual route achieved 0.209 performed pitch-class F1 on this cohort.
All benchmark audio is synthesized Slakh with simulated live conditions; no actual
concert performance or backing vocals were evaluated.
With the same dedicated-only inputs, pooled exact raw F1 improved from 0.082 to 0.216
and performed pitch-class F1 from 0.130 to 0.233. Brass and woodwind led the named-family
gains; strings remain weak. The cross-route comparison does not establish a new default.
Stem audio and existing saved sources are unchanged. See the
[non-band audio evaluation](../research/nonband_audio/README.md) and the separate
[transcription ground-truth benchmark](../research/transcription_gt/README.md).

Studio's heavier specialists `--tsumugi-guitar`, `--tsumugi-synth`, and
`--tsumugi-keys` use the existing isolated Music Copy worker for the requested labeled
stems. The worker preserves the stock mono/stereo input path and uses Studio's
floating-point mono decode for unsupported containers and inputs with more than
two channels. The archived stem and its source hash remain the original input.
Recognized synth stems in new model-assisted Studio sessions automatically select
installed Tsumugi assets after the [prospective multi-engine panel](../research/synth-panel.md)
passed the release gates. `--no-tsumugi-synth` selects the existing Basic Pitch route.
The standalone `audio_transcription transcribe --method basic-pitch` command retains
its explicit Basic Pitch contract. The earlier reviewer's new-performance panel favors Tsumugi on
isolated and separated tonal lead/pad clips; piano/organ results vary by patch. Historical
GuitarSet/Slakh comparisons are threshold-held-out, not verified training-independent.
Synth selection preserves stem audio, layer IDs, arrangement base roles and other tracks' decoders.
The historical synth comparator used the PR #40
admission; see the corrected baseline above. At audited revision `009d491`, verified SW Tsumugi
guitar could incorrectly carry `guitar_from_mix: true`. New analyses mark only the actual
specialized Basic Pitch route; check the backend in historical receipts.
Keep Basic Pitch for separated guitar: on three
retrospective verified SW outputs master `8dc32be` scores 0.503/0.346 versus stock Tsumugi 0.197/0.178.
MuScriptor remains research-only. Select one synth decoder; Tsumugi guitar can use
optional guitar-string evidence but not the Basic Pitch-validated technique cues.
See [usage and model requirements](../usage.md#command-line).

## Entry points

`audio_transcription.py` validates the input bundle and dispatches the selected action.
`stem_transcription.py` uses the extracted note grid, Basic Pitch and source MIDI writer under
`acoustic/`. The optional `musiccopy.transcription` modules provide the isolated worker commands.

## Results

Each selected layer has a `<stem>.notes.json` and `<stem>.mid`. Result `manifest.json` carries
the source and timeline identities, sample clock, separation model evidence, and artifact hashes.
Note timestamps are seconds on the prepared clock. Positions on the original recording require
adding the recording manifest's trim offset. DSP also writes `source.json` for the
[rearrange CLI](../usage.md#command-line). It includes aligned source paths,
bar-level note and technique candidates, and uncertainty. Keep the referenced recording
and stem bundles at the paths recorded in `source.json`, since these can be absolute.

Use a new output directory for each run. Successful runs include `manifest.json`.
The results have `listening_verified: false`. Estimated pitches, transients and effect
measurements require a musical review before they are used as confirmed notation.

## Verify

```sh
uv run --locked python -m unittest discover -s tests -p test_audio_transcription.py
uv run --locked pytest -q checks/test_stem_transcription.py
```

The Studio development environment provides the audio test dependencies. `make check`
runs the inspect-stems tests and the shared audio accuracy, note grid, harmony, and TabCNN
decoder tests, including the DSP command check. The second command above runs only that check.
A previous Basic Pitch smoke test produced identical note JSON and MIDI on macOS and Linux arm64
using the same input bundle and checkpoint.
A generated eight-second chord sequence was prepared by recording-timeline, separated locally by
Demucs, and transcribed by DSP and Basic Pitch. Test a short reviewed excerpt before relying
on a model for difficult passages. The acceptance check compares pitch, onset and release
against the excerpt and records unreviewed notes by stem.


For an explicitly identified MiniFreak synth stem, append `--synth-pitch-ranker` to the
Basic Pitch command (with `--stem synth` or another recognized synth-family label).
It is incompatible with DSP. The opt-in is recorded under `transcription.synth_pitch_ranker`
in the candidate manifest; the original method and v1 structure stay unchanged.
The default remains the ordinary release-refined synth decoder due to Slakh register regressions.
See [synth pitch accuracy](../research/synth-pitch.md).

For general synth material, append `--synth-pitch-combined` instead. It selects a
conservative pitch hypothesis only when both waveform and network evidence support
it, and re-evaluates weak candidates and attack timing. When clip-level evidence
is insufficient, it returns the opt-in's original PR #40-admission, release-refined candidates
unchanged. The manifest records
`transcription.synth_pitch_combined: true` only when selected. Both opt-ins require
Basic Pitch and a recognized synth stem; they are mutually exclusive. Selecting the opt-in does not change the default path for runs without the flag. See the [general synth pitch benchmark](../research/general-synth-pitch.md).
