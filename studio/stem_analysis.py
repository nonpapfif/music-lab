"""Read and verify a recording-timeline handoff for stem analysis."""

import argparse
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, BinaryIO

from acoustic.meter_map import bar_meter, bar_swing, validate_meter_map

Record = dict[str, Any]
SAMPLE_RATE = 44_100
TIME_TOLERANCE = 2 / SAMPLE_RATE


def record(value: Any, label: str) -> Record:
    if not isinstance(value, dict):
        raise TypeError(f"{label} must be an object")
    return value


def number(value: Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not -sys.float_info.max <= value <= sys.float_info.max
    ):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-fA-F]{64}", value) is None:
        raise ValueError(f"{label} must be a 64-digit SHA-256")
    return value.lower()


def unique_fields(pairs: list[tuple[str, Any]]) -> Record:
    result: Record = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate manifest field: {key}")
        result[key] = value
    return result


def audio_file(bundle: Path, value: Any) -> Path:
    if (
        not isinstance(value, str)
        or any(part in {"", ".", ".."} for part in value.split("/"))
        or any(char in value for char in ("\\", ":", "\x00"))
        or Path(value).suffix.lower() != ".flac"
    ):
        raise ValueError("audio.path must be a relative FLAC path inside the bundle")
    path = (bundle / value).resolve(strict=True)
    if not path.is_relative_to(bundle) or not path.is_file():
        raise ValueError("audio.path must resolve to a file inside the bundle")
    return path


def flac_streaminfo(stream: BinaryIO) -> tuple[int, int, int]:
    header = stream.read(42)
    if (
        len(header) != 42
        or header[:4] != b"fLaC"
        or (header[4] & 0x7F) != 0
        or int.from_bytes(header[5:8], "big") != 34
    ):
        raise ValueError("audio.path must contain a native FLAC STREAMINFO block")
    # STREAMINFO packs the sample rate, channel count and frame count in one word.
    packed = int.from_bytes(header[18:26], "big")
    return packed >> 44, ((packed >> 41) & 0x07) + 1, packed & ((1 << 36) - 1)


def validate_source(source: Record, duration: float, recording_id: str, audio_digest: str) -> None:
    kind = source.get("kind")
    if kind not in ("local", "youtube", "prepared"):
        raise ValueError("source.kind must be local, youtube or prepared")
    for key in ("version", "url", "source_id"):
        if source.get(key) is not None and not isinstance(source[key], str):
            raise ValueError(f"source.{key} must be text or null")
    basis = source.get("identity_basis")
    if basis not in ("original-sha256", "prepared-sha256"):
        raise ValueError("source.identity_basis must be original-sha256 or prepared-sha256")
    if basis == "prepared-sha256" and recording_id != audio_digest:
        raise ValueError("recording_id must match audio.sha256 for a prepared-sha256 identity")
    if type(source.get("boundary_verified")) is not bool:
        raise ValueError("source.boundary_verified must be true or false")
    gain = number(source.get("gain_db"), "source.gain_db")
    if kind != "prepared" and gain != -4:
        raise ValueError("source.gain_db must be -4 for a newly prepared v1 bundle")
    offset = number(source.get("trim_offset_seconds"), "source.trim_offset_seconds")
    end = number(source.get("trim_end_seconds"), "source.trim_end_seconds")
    if not 0 <= offset < end or not math.isclose(
        end - offset, duration, rel_tol=0, abs_tol=TIME_TOLERANCE
    ):
        raise ValueError("source trim bounds must match the prepared audio duration")
    if source.get("original_duration_seconds") is not None:
        original = number(source["original_duration_seconds"], "source.original_duration_seconds")
        if original <= 0 or end > original + TIME_TOLERANCE:
            raise ValueError("source trim end exceeds the original recording duration")


def interval(row: Record, label: str, duration: float) -> tuple[float, float]:
    start = number(row.get("start"), f"{label}.start")
    end = number(row.get("end"), f"{label}.end")
    if not 0 <= start < end <= duration + TIME_TOLERANCE:
        raise ValueError(f"{label} must be a nonempty interval in prepared audio seconds")
    return start, end


def validate_timeline(timeline: Record, duration: float) -> None:
    if timeline.get("coordinate_system") != "prepared-audio-seconds":
        raise ValueError("timeline.coordinate_system must be prepared-audio-seconds")
    if not 4 <= number(timeline.get("tempo"), "timeline.tempo") <= 300:
        raise ValueError("timeline.tempo must be between 4 and 300 BPM")
    meter = timeline.get("beats_per_bar")
    if type(meter) is not int or not 1 <= meter <= 16:
        raise ValueError("timeline.beats_per_bar must be an integer from 1 to 16")
    steps = timeline.get("steps_per_beat")
    if type(steps) is not int or steps not in (1, 2, 4):
        raise ValueError("timeline.steps_per_beat must be 1, 2 or 4")
    validate_meter_map(timeline.get("meter_map"), steps)
    downbeat = record(timeline.get("first_downbeat"), "timeline.first_downbeat")
    if not 0 <= number(downbeat.get("seconds"), "timeline.first_downbeat.seconds") < duration:
        raise ValueError("timeline.first_downbeat.seconds must be within the prepared audio")

    bars = timeline.get("bars")
    if not isinstance(bars, list) or not bars:
        raise ValueError("timeline.bars must be a nonempty array")
    bounds = []
    previous_end = 0.0
    for index, value in enumerate(bars, 1):
        label = f"timeline.bars[{index - 1}]"
        bar = record(value, label)
        if type(bar.get("bar")) is not int or bar["bar"] != index:
            raise ValueError(f"{label}.bar must be {index}")
        start, end = interval(bar, label, duration)
        if abs(start - previous_end) > TIME_TOLERANCE:
            raise ValueError(f"{label} must start at {previous_end} seconds to cover the audio")
        local_meter = bar_meter(bar, meter)
        bar_swing(bar, steps)
        if "beat_clock" in bar and bar["beat_clock"] != "declared":
            raise ValueError(f"{label}.beat_clock must be declared when present")
        for key in ("beats", "cell_starts"):
            points = bar.get(key)
            if not isinstance(points, list) or not points:
                raise ValueError(f"{label}.{key} must be a nonempty array")
            if "beats_per_bar" in bar or "swing" in bar or "beat_clock" in bar:
                limit = local_meter if key == "beats" else local_meter * steps
                if len(points) > limit:
                    raise ValueError(f"{label}.{key} exceeds the declared meter")
            previous_point = start
            for value_at in points:
                point = number(value_at, f"{label}.{key}")
                if not max(start, previous_point) - TIME_TOLERANCE <= point <= end + TIME_TOLERANCE:
                    raise ValueError(f"{label}.{key} must be ordered times within the bar")
                previous_point = point
        bounds.append((start, end))
        previous_end = end
    if abs(previous_end - duration) > TIME_TOLERANCE:
        raise ValueError("timeline.bars must end at the prepared audio duration")

    sections = timeline.get("sections")
    if not isinstance(sections, list):
        raise TypeError("timeline.sections must be an array")
    for index, value in enumerate(sections):
        label = f"timeline.sections[{index}]"
        section = record(value, label)
        first, last = section.get("start_bar"), section.get("end_bar")
        if type(first) is not int or type(last) is not int or not 1 <= first <= last <= len(bars):
            raise ValueError(f"{label} must reference valid start_bar and end_bar numbers")
        start, end = interval(section, label, duration)
        if abs(start - bounds[first - 1][0]) > TIME_TOLERANCE or (
            abs(end - bounds[last - 1][1]) > TIME_TOLERANCE
        ):
            raise ValueError(f"{label} times must match its first and last bars")

    if "key_sections" in timeline:
        regions = timeline["key_sections"]
        if not isinstance(regions, list) or not regions:
            raise ValueError("timeline.key_sections must be a nonempty array")
        next_bar = 1
        for value in regions:
            region = record(value, "timeline.key_sections")
            first, last = region.get("start_bar"), region.get("end_bar")
            if (
                type(first) is not int
                or type(last) is not int
                or first != next_bar
                or not first <= last <= len(bars)
            ):
                raise ValueError("timeline.key_sections must cover consecutive bars")
            next_bar = last + 1
        if next_bar != len(bars) + 1:
            raise ValueError("timeline.key_sections must cover all bars")


def inspect_timeline(manifest_path: Path) -> Record:
    path = manifest_path.resolve(strict=True)
    manifest = record(
        json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_fields), "manifest"
    )
    if type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1:
        raise ValueError("Unsupported manifest schema_version; expected 1")
    recording_id = sha256(manifest.get("recording_id"), "recording_id")
    title = manifest.get("title")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("title must be nonempty text")

    audio = record(manifest.get("audio"), "audio")
    expected_audio = sha256(audio.get("sha256"), "audio.sha256")
    frames = audio.get("frames")
    duration = number(audio.get("duration_seconds"), "audio.duration_seconds")
    if (
        type(audio.get("sample_rate")) is not int
        or audio["sample_rate"] != SAMPLE_RATE
        or type(audio.get("channels")) is not int
        or audio["channels"] != 2
    ):
        raise ValueError("audio must use 44100 Hz and two channels")
    if type(frames) is not int or not 0 < frames <= sys.maxsize or duration <= 0:
        raise ValueError("audio.frames and audio.duration_seconds must be positive")
    if abs(duration - frames / SAMPLE_RATE) > TIME_TOLERANCE:
        raise ValueError("audio.duration_seconds does not match audio.frames at 44100 Hz")
    validate_source(
        record(manifest.get("source"), "source"), duration, recording_id, expected_audio
    )

    timeline = record(manifest.get("timeline"), "timeline")
    expected_revision = sha256(manifest.get("timeline_revision"), "timeline_revision")
    timeline_bytes = json.dumps(
        timeline, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    if hashlib.sha256(timeline_bytes).hexdigest() != expected_revision:
        raise ValueError("timeline_revision does not match the manifest timeline")
    validate_timeline(timeline, duration)

    resolved = audio_file(path.parent, audio.get("path"))
    with resolved.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_audio:
            raise ValueError(f"audio.sha256 does not match the prepared file at {resolved}")
        stream.seek(0)
        if flac_streaminfo(stream) != (audio["sample_rate"], audio["channels"], frames):
            raise ValueError("FLAC sample rate, channels or frame count do not match the manifest")
    return {**manifest, "audio_path": str(resolved)}


def inspect_layer_map(path: Path) -> Record:
    """Read historical reviewed evidence without promoting a model estimate."""
    item = record(json.loads(path.read_text()), "instrument map")
    layers = item.get("layers")
    if not isinstance(layers, list) or not layers:
        raise ValueError("An instrument map needs at least one layer")
    identifiers: set[str] = set()
    presence: dict[str, int] = {}
    for value in layers:
        layer = record(value, "layer")
        identifier = layer.get("layer_id")
        state = layer.get("presence")
        if not isinstance(identifier, str) or not identifier or identifier in identifiers:
            raise ValueError("Layer identifiers must be distinct and nonempty")
        if not isinstance(state, str) or not state:
            raise ValueError(f"Layer {identifier} is missing a presence label")
        identifiers.add(identifier)
        presence[state] = presence.get(state, 0) + 1
    return {"instrument_map": item, "presence_counts": presence}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect-timeline", help="Verify a recording-timeline bundle")
    inspect.add_argument("manifest", type=Path)
    layers = commands.add_parser("inspect-layer-map", help="Inspect historical layer evidence")
    layers.add_argument("manifest", type=Path)
    separate = commands.add_parser("separate", help="Separate selected local stems")
    separate.add_argument("manifest", type=Path)
    separate.add_argument("output", type=Path)
    separate.add_argument("--model", required=True)
    separate.add_argument("--targets", required=True, nargs="+")
    separate.add_argument("--assets-root", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "inspect-layer-map":
            print(json.dumps(inspect_layer_map(args.manifest), indent=2, allow_nan=False))
            return
        record = inspect_timeline(args.manifest)
        if args.command == "inspect-timeline":
            print(json.dumps(record, indent=2, allow_nan=False))
        else:
            from stem_separation.bundle import separate_bundle

            if args.assets_root:
                os.environ["MCOPY_ASSETS_ROOT"] = str(args.assets_root.absolute())
            separate_bundle(record, args.output, args.model, args.targets)
            print(args.output.absolute() / "manifest.json")
    except (OSError, ValueError, RuntimeError, TypeError) as error:
        {"inspect-timeline": inspect, "inspect-layer-map": layers, "separate": separate}[
            args.command
        ].error(str(error))


if __name__ == "__main__":
    main()
