"""Verify aligned stems and generate local note candidates."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, NoReturn

from acoustic.recording_manifest import timeline_hash
from stem_analysis import sha256 as digest

Record = dict[str, Any]
Clock = tuple[int, int, int]


def unique_fields(pairs: list[tuple[str, Any]]) -> Record:
    result: Record = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def invalid_constant(value: str) -> NoReturn:
    raise ValueError(f"Invalid JSON constant: {value}")


def record(value: Any, label: str) -> Record:
    if not isinstance(value, dict):
        raise TypeError(f"{label} must be a JSON object")
    return value


def load_json(data: bytes, label: str) -> Record:
    try:
        value = json.loads(data, object_pairs_hook=unique_fields, parse_constant=invalid_constant)
    except ValueError as error:
        raise ValueError(f"{label}: {error}") from error
    return record(value, label)


def load_manifest(path: Path, label: str) -> Record:
    manifest = load_json(path.read_bytes(), label)
    version = manifest.get("schema_version")
    if type(version) is not int or version != 1:
        raise ValueError(f"{label} schema_version must be 1")
    return manifest


def audio_clock(data: Record, label: str) -> Clock:
    rate, channels, frames = (data.get(key) for key in ("sample_rate", "channels", "frames"))
    if type(rate) is not int or rate != 44_100 or type(channels) is not int or channels != 2:
        raise ValueError(f"{label} must use a 44100 Hz stereo sample clock")
    if type(frames) is not int or not 0 < frames < (1 << 36):
        raise ValueError(f"{label}.frames must be a positive FLAC frame count")
    return rate, channels, frames


def artifact_path(bundle: Path, value: Any, suffix: str, label: str) -> Path:
    if (
        not isinstance(value, str)
        or any(part in {"", ".", ".."} for part in value.split("/"))
        or any(char in value for char in ("\\", ":", "\x00"))
        or Path(value).suffix.lower() != suffix
    ):
        raise ValueError(f"{label} must be a relative {suffix} path inside the bundle")
    path = (bundle / value).resolve(strict=True)
    if not path.is_relative_to(bundle) or not path.is_file():
        raise ValueError(f"{label} must resolve to a file inside the bundle")
    return path


def verify_flac(path: Path, sha256: str, clock: Clock, label: str) -> None:
    with path.open("rb") as stream:
        header = stream.read(42)
        if (
            len(header) != 42
            or header[:4] != b"fLaC"
            or (header[4] & 0x7F) != 0
            or int.from_bytes(header[5:8], "big") != 34
        ):
            raise ValueError(f"{label} must contain a native FLAC STREAMINFO block")
        # STREAMINFO packs the sample rate, channel count and frame count in one word.
        packed = int.from_bytes(header[18:26], "big")
        actual_clock = packed >> 44, ((packed >> 41) & 0x07) + 1, packed & ((1 << 36) - 1)
        if actual_clock != clock:
            raise ValueError(f"{label} sample rate, channels or frame count do not match")
        stream.seek(0)
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
            raise ValueError(f"{label}.sha256 does not match the file at {path}")


def verify_recording(
    path: Path, recording_id: str, timeline_revision: str, source_sha256: str, clock: Clock
) -> Record:
    path = path.resolve(strict=True)
    recording = load_manifest(path, "Recording manifest")
    if digest(recording.get("recording_id"), "Recording recording_id") != recording_id:
        raise ValueError("Recording recording_id does not match the stem bundle")
    if (
        digest(recording.get("timeline_revision"), "Recording timeline_revision")
        != timeline_revision
    ):
        raise ValueError("Recording timeline_revision does not match the stem bundle")
    timeline = record(recording.get("timeline"), "Recording timeline")
    if timeline_hash(timeline) != timeline_revision:
        raise ValueError("Recording timeline does not match its timeline_revision")
    audio = record(recording.get("audio"), "Recording audio")
    if digest(audio.get("sha256"), "Recording audio.sha256") != source_sha256:
        raise ValueError("Recording audio.sha256 does not match the stem bundle source audio")
    if audio_clock(audio, "Recording audio") != clock:
        raise ValueError("Recording audio sample clock does not match the stem bundle")
    audio_file = artifact_path(path.parent, audio.get("path"), ".flac", "Recording audio.path")
    verify_flac(audio_file, source_sha256, clock, "Recording audio")
    return recording


def inspect_stems(manifest_path: Path, recording_path: Path | None = None) -> Record:
    path = manifest_path.resolve(strict=True)
    manifest = load_manifest(path, "Stem manifest")
    recording_id = digest(manifest.get("recording_id"), "recording_id")
    timeline_revision = digest(manifest.get("timeline_revision"), "timeline_revision")
    source_sha256 = digest(manifest.get("source_audio_sha256"), "source_audio_sha256")
    clock = audio_clock(manifest, "Stem manifest")
    model = record(manifest.get("model"), "model")
    if not isinstance(model.get("id"), str) or not model["id"].strip():
        raise ValueError("model.id must be nonempty text")
    stems = record(manifest.get("stems"), "stems")
    if not stems:
        raise ValueError("stems must list at least one audio file")

    if recording_path is not None:
        verify_recording(recording_path, recording_id, timeline_revision, source_sha256, clock)

    stem_paths = {}
    for name, value in stems.items():
        if re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) is None:
            raise ValueError(f"Invalid stem name: {name!r}")
        label = f"stems.{name}"
        stem = record(value, label)
        expected = digest(stem.get("sha256"), f"{label}.sha256")
        audio_file = artifact_path(path.parent, stem.get("path"), ".flac", f"{label}.path")
        verify_flac(audio_file, expected, clock, label)
        stem_paths[name] = str(audio_file)

    layer_map = record(manifest.get("layer_map"), "layer_map")
    expected = digest(layer_map.get("sha256"), "layer_map.sha256")
    layer_file = artifact_path(path.parent, layer_map.get("path"), ".json", "layer_map.path")
    layer_bytes = layer_file.read_bytes()
    if hashlib.sha256(layer_bytes).hexdigest() != expected:
        raise ValueError(f"layer_map.sha256 does not match the file at {layer_file}")
    layers = load_json(layer_bytes, "Layer map")
    for key, identity in (
        ("recording_id", recording_id),
        ("timeline_revision", timeline_revision),
        ("source_audio_sha256", source_sha256),
    ):
        if digest(layers.get(key), f"layer_map.{key}") != identity:
            raise ValueError(f"layer_map.{key} does not match the stem bundle")
    if layers.get("coordinate_system") != "prepared-audio-seconds":
        raise ValueError("layer_map.coordinate_system must be prepared-audio-seconds")
    entries = layers.get("layers")
    if not isinstance(entries, list):
        raise TypeError("layer_map.layers must be an array")
    layer_ids: set[str] = set()
    for index, entry in enumerate(entries):
        label = f"layer_map.layers[{index}]"
        layer_id = record(entry, label).get("layer_id")
        if not isinstance(layer_id, str) or not layer_id.strip():
            raise ValueError(f"{label}.layer_id must be nonempty text")
        if layer_id in layer_ids:
            raise ValueError(f"Duplicate layer_map layer_id: {layer_id!r}")
        layer_ids.add(layer_id)
    missing = stems.keys() - layer_ids
    if missing:
        raise ValueError(f"layer_map.layers is missing stem layers: {', '.join(sorted(missing))}")
    return {**manifest, "stem_paths": stem_paths}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect-stems", help="Verify a stem-analysis bundle")
    inspect.add_argument("manifest", type=Path)
    inspect.add_argument("--recording", type=Path, help="Matching recording-timeline manifest")
    transcribe = commands.add_parser("transcribe", help="Generate local note candidates and MIDI")
    transcribe.add_argument("manifest", type=Path)
    transcribe.add_argument("--recording", type=Path, help="Matching recording-timeline manifest")
    transcribe.add_argument("--stem", action="append", required=True, help="Stem ID, repeatable")
    transcribe.add_argument("--output", type=Path, required=True, help="New output directory")
    transcribe.add_argument("--method", choices=("basic-pitch", "dsp"), default="basic-pitch")
    transcribe.add_argument("--checkpoint", type=Path, help="Existing Basic Pitch ONNX file")
    pitch_decoder = transcribe.add_mutually_exclusive_group()
    pitch_decoder.add_argument(
        "--synth-pitch-ranker",
        action="store_true",
        help="Opt into the experimental MiniFreak synth pitch hypothesis ranker",
    )
    pitch_decoder.add_argument(
        "--synth-pitch-combined",
        action="store_true",
        help="Opt into the measured general synth timing and pitch combiner",
    )
    args = parser.parse_args()
    try:
        if args.command == "inspect-stems":
            result = inspect_stems(args.manifest, args.recording)
            print(json.dumps(result, indent=2, allow_nan=False))
        else:
            from stem_transcription import transcribe_stems

            print(
                transcribe_stems(
                    args.manifest,
                    args.recording,
                    args.stem,
                    args.output,
                    args.method,
                    args.checkpoint,
                    synth_pitch_ranker=args.synth_pitch_ranker,
                    synth_pitch_combined=args.synth_pitch_combined,
                )
            )
    except (ImportError, OSError, ValueError, RuntimeError, TypeError) as error:
        commands.choices[args.command].error(str(error))


if __name__ == "__main__":
    main()
