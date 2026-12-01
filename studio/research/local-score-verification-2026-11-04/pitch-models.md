# Local pitch and vocal note verification

Research date: 2026-11-04 (KST). All external sources below were retrieved on this date.
Evidence is limited to source code, documentation, package metadata, and checkpoint
metadata. No weights were downloaded, no packages were installed, and no inference
or listening test was run.

## Decision

Use the installed librosa pYIN as the first independent pitch check. For an actual
lead vocal note candidate, first check whether the already cached MuScriptor can
serve the intended, permitted pilot. If a dedicated lead vocal route is needed, test
one Tsumugi `vocal` checkpoint against pYIN and annotated audio. The checkpoint
reuses the existing transcription family and adds about 56 MB. Keep the other
downloads deferred until a specific failure justifies them.

| Need | First choice | Escalation |
| --- | --- | --- |
| One pitch contour for a clear lead vocal, bass, or single-note guitar line | pYIN on the aligned stem | torchcrepe tiny if pYIN misses material on a clean stem |
| Lead vocal note starts, ends, and pitches | Existing permitted local note candidate, or Tsumugi `vocal` on the lead vocal stem | Basic Pitch only if an independent note event pass adds measurable value |
| Vocal F0 when separation bleed makes stem evidence unreliable | Compare alternate aligned audio and abstain when the target is ambiguous | RMVPE on the original mix if a vocal-specific contour would resolve that failure |
| Chords, drum hits, singer assignment, score rhythm, or phrasing | Separate evidence for each claim | Do not treat an F0 model as an all-part verifier |

The comparison is per target part, not one global agreement score. Independent
algorithms on the same separated stem can share errors from the separation. Two
CREPE ports are the same model family; two Tsumugi checkpoints are the same AMT
family. Neither pair supplies a second independent model opinion.

## Existing route and lead vocal checkpoint

- **Local inspection.** `python -m musiccopy.transcription.audio_worker` accepts guitar, bass, drums, and
  several keyboard/other families. It maps these to four local Tsumugi weights.
  It rejects a vocal part and writes timestamped notes as `machine_candidates`.
  The `models/transcription` inventory has no dedicated Tsumugi vocal weights.
  The project environment reports arm64, Python 3.12.15, torch/torchaudio 2.11.0,
  and librosa 1.0.0. Its installed librosa source contains `pyin`. This establishes
  availability, not quality or runtime performance.
- **pYIN.** Probabilistic YIN and Viterbi decoding return frame F0, voiced flags, and
  voicing probabilities. The NumPy API needs no pretrained weights. Run it on a
  dominant isolated line, with a target-specific range and recorded frame alignment.
  Use it as separate pitch evidence for Tsumugi notes, not as an onset or multi-note
  detector. [librosa pYIN documentation](https://librosa.org/doc/0.11.0/generated/librosa.pyin.html)
- **Tsumugi.** Upstream documents `vocal` as lead vocal fine-tuning. The CLI maps it
  to `best_model_vocal.pth`, and the publisher's model repository declares MIT for
  its artifacts. The GitHub code has its own MIT license. The pinned HF revision
  `c6ee8a22626cd7185031ee71ce7cea27ec862781` lists 56,067,564 bytes for `vocal`
  and SHA-256 `dfc0db521448b7827883bc685676061843604edfab94bac3b5af5ea4f851daa0`.
  Use an explicit verified local checkpoint for a later offline pilot. The
  upstream CLI can download a missing file even when given a path.
  [Model variants](https://github.com/anime-song/tsumugi/blob/eba1c7d05e4d6a53cc4e8916d742d9623a3fdc38/README.md#key-arguments),
  [checkpoint resolution](https://github.com/anime-song/tsumugi/blob/eba1c7d05e4d6a53cc4e8916d742d9623a3fdc38/instrument_agnostic_amt/amt/cli/infer.py#L44-L73),
  [code license](https://github.com/anime-song/tsumugi/blob/eba1c7d05e4d6a53cc4e8916d742d9623a3fdc38/LICENSE),
  [pinned publisher weight metadata](https://huggingface.co/api/models/anime-song/instrument_agnostic_amt/revision/c6ee8a22626cd7185031ee71ce7cea27ec862781?blobs=true)
- **Tsumugi scope.** `vocal_harmony_v1_5` is the documented Colab vocal-stem option,
  but uses one pitch slot per part. Its 57,150,903-byte artifact is a separate
  candidate only if backing harmony is required. The vendored stem filter uses
  `melody`, `vocal_harmony`, and `choir` for `vocals`; the model type `vocal`
  is not an instrument class. None of these labels establishes who sang a line.
  Upstream flags errors on fast runs and swing, extra note splits, and
  timing offsets from stems. It documents CPU and MPS and reports Apple Silicon
  testing on its own torch 2.13.0 setup. That does not verify this checkpoint
  with the project's torch 2.11.0. Test the vendored loader first; do not change the
  project runtime to match upstream as part of this pilot.
  [Upstream setup and limitations](https://github.com/anime-song/tsumugi/blob/eba1c7d05e4d6a53cc4e8916d742d9623a3fdc38/README.md),
  [stem filter](https://github.com/anime-song/tsumugi/blob/eba1c7d05e4d6a53cc4e8916d742d9623a3fdc38/instrument_agnostic_amt/amt/inference/instruments.py#L10-L26),
  [pinned weight metadata](https://huggingface.co/api/models/anime-song/instrument_agnostic_amt/revision/c6ee8a22626cd7185031ee71ce7cea27ec862781?blobs=true)
- **Cached alternative.** The project inventory includes MuScriptor large and
  `environments/muscriptor`. Reuse would add no checkpoint download. The
  [publisher's weight card](https://huggingface.co/MuScriptor/muscriptor-large)
  specifies CC BY-NC 4.0 and additional input and use conditions. Local presence
  does not establish permission for a given source or vocal accuracy.

## Additional models

### torchcrepe / original CREPE

CREPE estimates one F0 for monophonic audio. torchcrepe converts the original
tiny and full CREPE weights to PyTorch and can return periodicity. Use it for
an independent pitch contour against Tsumugi on a single clear line. It does
not assign singers, transcribe chords, or segment notes. The maintainer notes
that silent input can yield high-confidence pitch; validate voicing and silence
handling before trusting its output. [CREPE paper](https://arxiv.org/abs/1802.06182),
[torchcrepe maintainer documentation](https://github.com/maxrmorrison/torchcrepe/blob/19e2ec3d494c0797a5ff2a11408ec5838fba6681/README.md)

- **Size and license.** Tiny is 1,962,363 bytes; full is 88,991,291 bytes. The
  0.0.24 wheel is 72,326,298 bytes compressed and packages both; selecting tiny
  for inference does not make the normal install a 2 MB download. torchcrepe
  and CREPE code are MIT. The torchcrepe repository ships converted assets in
  its MIT distribution and credits the original CREPE checkpoints. No separate
  checkpoint license statement was identified; retain both sources and notices.
  Original CREPE's build fetches all five H5 capacities from its models branch;
  this adds a TensorFlow path with no independence gain over torchcrepe.
  [Git tree sizes](https://api.github.com/repos/maxrmorrison/torchcrepe/git/trees/19e2ec3d494c0797a5ff2a11408ec5838fba6681?recursive=1),
  [wheel metadata](https://pypi.org/pypi/torchcrepe/0.0.24/json),
  [package assets](https://github.com/maxrmorrison/torchcrepe/blob/19e2ec3d494c0797a5ff2a11408ec5838fba6681/setup.py),
  [torchcrepe license](https://github.com/maxrmorrison/torchcrepe/blob/19e2ec3d494c0797a5ff2a11408ec5838fba6681/LICENSE),
  [original CREPE build](https://github.com/marl/crepe/blob/c9b71ce61491454125a0693f584f7244f29d9884/setup.py),
  [original CREPE license](https://github.com/marl/crepe/blob/c9b71ce61491454125a0693f584f7244f29d9884/LICENSE).
- **Runtime.** The tensor API explicitly defaults to CPU and supports a device
  argument. It is not proof of MPS compatibility, and the resampling path uses
  CPU NumPy. The 2025 wheel leaves torch and torchaudio unpinned and adds
  `resampy`, absent in the project environment. The convenience file loader calls
  `torchaudio.load`, which requires TorchCodec in torchaudio 2.11; TorchCodec is
  absent locally. For a later pilot, decode audio through the project's existing
  audio path and pass a mono tensor. Verify dependency resolution and CPU output
  before any accelerator check.
  [Tensor API](https://github.com/maxrmorrison/torchcrepe/blob/19e2ec3d494c0797a5ff2a11408ec5838fba6681/torchcrepe/core.py),
  [file loader](https://github.com/maxrmorrison/torchcrepe/blob/19e2ec3d494c0797a5ff2a11408ec5838fba6681/torchcrepe/load.py),
  [TorchAudio 2.11 load](https://docs.pytorch.org/audio/stable/generated/torchaudio.load.html).

### RMVPE

RMVPE targets vocal F0 directly in polyphonic music. This provides a different
model and input path for checking a Tsumugi note derived from a stem. The authors
evaluate pitch and voicing, not lyric syllables or complete notes. Their result
does not prove that the RVC checkpoint will follow the intended lead through
doubles, harmonies, or local recordings. [RMVPE paper](https://arxiv.org/abs/2306.15412),
[reference evaluation](https://github.com/Dream-High/RMVPE/blob/a6db1cd7d26014aa739383367afd9bab57fc624c/evaluate.py)

- **Size and license.** Dream-High's Apache-2.0 reference repository contains
  code but no checkpoint in the checked tree. RVC credits its own pretrained
  model to yxlllc and RVC-Boss and links the artifact host. That host tags the
  weight repository MIT. The `rmvpe.pt` state dictionary is 181,184,272 bytes;
  `rmvpe.onnx` is 361,688,443 bytes. Record the precise artifact and provenance
  rather than inheriting the reference implementation's license.
  [Reference tree](https://api.github.com/repos/Dream-High/RMVPE/git/trees/a6db1cd7d26014aa739383367afd9bab57fc624c?recursive=1),
  [reference license](https://github.com/Dream-High/RMVPE/blob/a6db1cd7d26014aa739383367afd9bab57fc624c/LICENSE),
  [RVC credits](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/blob/81eed5e8f68b6bed1789f682fe78cdd324495afc/docs/en/README.en.md#credits),
  [weight metadata](https://huggingface.co/api/models/lj1995/VoiceConversionWebUI/tree/main?recursive=true),
  [weight card](https://huggingface.co/lj1995/VoiceConversionWebUI).
- **Runtime.** The MIT RVC implementation loads the RVC state dictionary in a
  local PyTorch path and supports CPU FP32 through its device configuration.
  The application setup targets Python 3.12 x64; the Apple arm64 target is
  unverified. The source has no dedicated MPS route in its default device
  selection. Verify the exact mel/STFT, network, and decode path on CPU before
  considering MPS. Pin only the needed F0 code and weights if the mixed-audio
  failure merits it; the full voice conversion app and its other assets do not
  belong in this verification path.
  [RVC license](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/blob/81eed5e8f68b6bed1789f682fe78cdd324495afc/LICENSE),
  [RVC RMVPE inference](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/blob/81eed5e8f68b6bed1789f682fe78cdd324495afc/infer/rmvpe.py),
  [device selection](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/blob/81eed5e8f68b6bed1789f682fe78cdd324495afc/configs/config.py),
  [RVC setup](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/blob/81eed5e8f68b6bed1789f682fe78cdd324495afc/docs/en/README.en.md#environment-setup).

### Spotify Basic Pitch

Basic Pitch is an independent, instrument-agnostic AMT model. It predicts
note, onset, and contour activations and converts them into pitched note events
with start/end seconds and optional pitch bends. It supports polyphony but
the publisher recommends one instrument at a time. A vocal stem can yield
note candidates; the output is not a lead-vs-harmony assignment or a score
with meter, lyrics, or phrasing. [Basic Pitch paper](https://arxiv.org/abs/2203.09893),
[publisher README](https://github.com/spotify/basic-pitch/blob/fa5997af0a8210982619003269994a1be25eddf3/README.md),
[note event code](https://github.com/spotify/basic-pitch/blob/fa5997af0a8210982619003269994a1be25eddf3/basic_pitch/note_creation.py)

- **Size and license.** Spotify's Apache-2.0 repo bundles model serializations
  under `saved_models`, with no separate model terms in that tree. ONNX is
  230,444 bytes; the Core ML package totals 269,600 bytes across its three files.
  The 0.4.0 wheel is 758,279 bytes before runtime dependencies.
  [Code license](https://github.com/spotify/basic-pitch/blob/fa5997af0a8210982619003269994a1be25eddf3/LICENSE),
  [model tree sizes](https://api.github.com/repos/spotify/basic-pitch/git/trees/fa5997af0a8210982619003269994a1be25eddf3?recursive=1),
  [wheel metadata](https://pypi.org/pypi/basic-pitch/0.4.0/json).
- **Runtime.** Spotify's Core ML loader selects `CPU_ONLY`. Its ONNX path
  includes a CPU provider; it is separate from PyTorch MPS. The 0.4.0 docs
  list Python 3.10 for Mac M1. On Darwin with Python greater than 3.11, package
  metadata requires `tensorflow-macos>=2.4.1,<2.15.1`. PyPI has no cp312
  wheel or sdist in that range, so normal PyPI resolution on this target
  cannot satisfy that dependency. The ONNX extra does not remove it. The
  wheel is from 2024; do not add its stack to the current environment. If
  independent note boundaries become necessary, validate an isolated supported
  Core ML environment or a separately pinned ONNX path with Spotify's
  pre/postprocessing and parity checks.
  [Inference runtimes](https://github.com/spotify/basic-pitch/blob/fa5997af0a8210982619003269994a1be25eddf3/basic_pitch/inference.py#L69-L180),
  [release documentation and dependency metadata](https://pypi.org/project/basic-pitch/0.4.0/),
  [published requirements](https://pypi.org/pypi/basic-pitch/0.4.0/json),
  [TensorFlow macOS release files](https://pypi.org/pypi/tensorflow-macos/json).

## Gates before adoption

1. **Local execution.** Pin code and checkpoint revision, SHA-256, and license
   separately. Check the dependency delta in an isolated environment before
   touching the working one. Decode one authorized short clip with downloads
   disabled and explicit CPU first. Record wall time, peak memory, device and
   fallback, model version, and source hashes. For any MPS claim, run actual
   inference on the same clips and compare with CPU; device detection alone
   does not qualify.
2. **Audio evidence.** Align the original, separated stems, and any alternate
   stem to one time base. Compare a clean sustained passage, fast syllables at
   the same pitch, vibrato or slides, rests, and passages with bleed or vocal
   doubling. Predeclare tolerances and keep an annotated comparison set apart
   from tuning clips. Score voiced precision/recall and pitch/octave errors
   separately from matched note onsets and offsets. For note comparison,
   [mir_eval's transcription criteria](https://mir-eval.readthedocs.io/latest/api/transcription.html)
   supply a starting point: 50 ms onset, 50 cents pitch, and the larger of
   50 ms or 20% of reference duration for offset.
3. **Arrangement evidence.** Retain the continuous F0 curve and discrete
   candidate notes separately. Test whether the candidate merges repeated
   syllables or splits vibrato. Establish rests, ties, lyric or breath boundaries,
   and grid placement with aligned onset/meter evidence and reference listening.
   Record conflicts and abstain on ambiguous passages. Agreement with pYIN can
   support pitch, but cannot pass those other checks or independently establish
   Guitar 1/2 roles, keyboard voicings, or drum hits.
4. **Adopt one addition only when useful.** If pYIN is adequate for pitch,
   retain it alone. If the first vocal note candidate fails, distinguish a
   pitch, boundary, or input-isolation problem before opening an escalation.
   Compare the selected addition on held-out clips and keep it only if it
   improves the failing check within the runtime budget. No new general AMT
   model is justified before assessing the cached candidate. These local paths
   need no per-song paid API after setup.
