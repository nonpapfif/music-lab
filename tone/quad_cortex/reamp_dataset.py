"""Load recorded QC audio without inventing unseen DI or knob responses."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pedalboard.io import AudioFile

SAMPLE_RATE = 48_000
ANALOG_ROUTE = "In 1 -> Out 3"
DIGITAL_ROUTE = "USB 5 -> USB 3/4"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _text(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected nonempty text")
    return value


def inside(root: Path, value: Any) -> Path:
    relative = Path(_text(value))
    path = root / relative
    if relative.is_absolute() or not path.resolve().is_relative_to(root):
        raise ValueError("Asset path leaves dataset root")
    return path


def _count(value: Any) -> int:
    if type(value) is not int or value < 1:
        raise ValueError("Expected a positive frame count")
    return value


@dataclass(frozen=True)
class AudioAsset:
    path: Path
    sha256: str
    frames: int

    @classmethod
    def parse(cls, root: Path, data: dict[str, Any]) -> AudioAsset:
        path = inside(root, data["path"])
        digest = _text(data["sha256"])
        if not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("Invalid SHA-256")
        if data["sample_rate"] != SAMPLE_RATE or data["channels"] != 1:
            raise ValueError("Expected 48 kHz mono asset")
        return cls(path, digest, _count(data["frames"]))

    def read(self) -> NDArray[np.float32]:
        if sha256(self.path) != self.sha256:
            raise ValueError(f"Audio hash mismatch: {self.path}")
        with AudioFile(str(self.path)) as stream:
            if (stream.samplerate, stream.num_channels, stream.frames) != (
                SAMPLE_RATE, 1, self.frames
            ):
                raise ValueError(f"Audio metadata mismatch: {self.path}")
            audio = np.asarray(stream.read(stream.frames), dtype=np.float32)
        if audio.shape != (1, self.frames) or not np.isfinite(audio).all():
            raise ValueError(f"Invalid audio samples: {self.path}")
        return audio


@dataclass(frozen=True)
class Block:
    name: str
    parameters: tuple[tuple[str, str], ...]

    @classmethod
    def parse(cls, data: dict[str, Any]) -> Block:
        settings = data["parameters"]
        if not isinstance(settings, dict) or not settings:
            raise ValueError("All displayed block parameters are required")
        return cls(_text(data["name"]), tuple(sorted(
            (_text(key), _text(value)) for key, value in settings.items()
        )))


@dataclass(frozen=True)
class Render:
    id: str
    kind: str
    input_id: str
    audio: AudioAsset
    blocks: tuple[Block, ...]
    slot: str
    capture: dict[str, Any]


class ReampDataset:
    """Exact lookup over verified captures; historical scenes are explicitly separate."""

    def __init__(self, manifest: Path):
        root = manifest.resolve().parent
        self.root = root
        data = json.loads(manifest.read_text())
        if data["schema_version"] != 1:
            raise ValueError("Unsupported reamp dataset schema")
        self.measurement_route = data.get("measurement_route", ANALOG_ROUTE)
        if self.measurement_route not in (ANALOG_ROUTE, DIGITAL_ROUTE):
            raise ValueError("Unsupported measurement route")
        self.timing_calibration: dict[str, Any] | None = data.get("timing_calibration")
        if self.timing_calibration is not None and not isinstance(self.timing_calibration, dict):
            raise ValueError("Invalid timing calibration metadata")
        self.inputs = {
            _text(key): AudioAsset.parse(root, value) for key, value in data["inputs"].items()
        }
        self.renders: dict[str, Render] = {}
        for item in data["renders"]:
            kind = item["kind"]
            if kind not in ("verified_reamp", "historical_scene"):
                raise ValueError("Unrecognized capture kind")
            slot = _text(item["slot"])
            match = re.fullmatch(r"([1-9]|[12][0-9]|3[0-2])[A-H]", slot)
            if not match:
                raise ValueError("Invalid standard-8 slot")
            capture = dict(item["capture"])
            blocks = tuple(Block.parse(block) for block in item["blocks"])
            if kind == "verified_reamp":
                if int(match[1]) < 8 or capture["readback_verified"] is not True:
                    raise ValueError("Fresh capture requires safe slot and verified readback")
                for key in ("firmware", "cortex_control_version", "route", "readback_receipt"):
                    _text(capture[key])
                if type(capture["latency_frames"]) is not int:
                    raise ValueError("Calibration latency is required")
                if capture["master"] != 50 or capture["route"] != self.measurement_route:
                    raise ValueError("Unexpected QC measurement route or master level")
                receipt = inside(root, capture["readback_receipt"])
                if sha256(receipt) != capture["readback_receipt_sha256"]:
                    raise ValueError("Readback receipt hash mismatch")
                observed = json.loads(receipt.read_text())
                if (observed["slot"] != slot
                    or any(observed[key] != capture[key] for key in (
                        "firmware", "cortex_control_version", "master", "route"
                    ))
                    or tuple(Block.parse(block) for block in observed["blocks"]) != blocks):
                    raise ValueError("Readback receipt does not match capture")
                if observed.get("catalog_plugin") != capture.get("catalog_plugin"):
                    raise ValueError("Catalog plugin identity mismatch")
                if "catalog_plugin" in capture:
                    _text(capture["catalog_plugin"])
                if self.measurement_route == DIGITAL_ROUTE:
                    for key in ("raw_stereo", "raw_stereo_sha256", "channel_reduction"):
                        _text(capture[key])
                    inside(root, capture["raw_stereo"])
                    if (not re.fullmatch(r"[0-9a-f]{64}", capture["raw_stereo_sha256"])
                        or type(capture["crop_start_frame"]) is not int
                        or capture["crop_start_frame"] < 0
                        or capture["channel_reduction"] not in ("identical_left", "mean")
                        or any(observed[key] != capture[key] for key in (
                            "raw_stereo", "raw_stereo_sha256", "crop_start_frame",
                            "channel_reduction", "latency_frames"
                        ))):
                        raise ValueError("Digital capture provenance mismatch")
                    source = data["inputs"].get(item["input_id"])
                    if source is None:
                        raise ValueError("Unknown DI identity")
                    expected = dict(
                        source_input_sha256=source["sha256"],
                        source_sha256=source["logic_source_sha256"],
                        crop_start_frame=source["logic_start_frame"],
                        duration_frames=source["frames"],
                    )
                    if (type(expected["crop_start_frame"]) is not int
                        or expected["crop_start_frame"] < 0
                        or not re.fullmatch(r"[0-9a-f]{64}", expected["source_sha256"])
                        or any(capture.get(key) != value or observed.get(key) != value
                               for key, value in expected.items())
                        or item["audio"]["frames"] != expected["duration_frames"]):
                        raise ValueError("Digital input provenance mismatch")
                    capture["latency_source"] = "initial_bypass_calibration"
                    if self.timing_calibration is not None:
                        capture["timing_calibration"] = self.timing_calibration
                else:
                    source = data["inputs"].get(item["input_id"])
                    if source is None:
                        raise ValueError("Unknown DI identity")
                    if any(x.get("source_input_sha256") != source["sha256"]
                           for x in (capture, observed)):
                        raise ValueError("Input provenance mismatch")
                    if observed.get("latency_frames", capture["latency_frames"]) != (
                            capture["latency_frames"]):
                        raise ValueError("Latency receipt mismatch")
            elif blocks or capture.get("readback_verified") is not False:
                raise ValueError("Historical scenes cannot claim verified block parameters")
            row = Render(_text(item["id"]), kind, _text(item["input_id"]),
                         AudioAsset.parse(root, item["audio"]), blocks, slot, capture)
            if row.input_id not in self.inputs or row.id in self.renders:
                raise ValueError("Unknown DI identity or duplicate render ID")
            self.renders[row.id] = row

    def candidates(self, input_id: str, amp: str, cab: str | None = None) -> list[Render]:
        """Enumerate only fresh verified recordings; no nearest-DI substitution."""
        if input_id not in self.inputs:
            raise KeyError(input_id)
        return [row for row in self.renders.values()
                if row.kind == "verified_reamp" and row.input_id == input_id
                and row.blocks and row.blocks[0].name == amp
                and (cab is None or len(row.blocks) > 1 and row.blocks[1].name == cab)]

    def lookup(self, input_id: str, input_sha256: str, blocks: tuple[Block, ...]) -> Render:
        """Return a capture for the precise played waveform and complete block readback."""
        if input_id not in self.inputs or self.inputs[input_id].sha256 != input_sha256:
            raise KeyError("No matching waveform identity")
        matches = [row for row in self.renders.values()
                   if row.kind == "verified_reamp" and row.input_id == input_id
                   and row.blocks == blocks]
        if len(matches) != 1:
            raise KeyError(f"Expected one exact capture; found {len(matches)}")
        return matches[0]

    def read(self, render_id: str, *, allow_historical: bool = False) -> NDArray[np.float32]:
        """Return unnormalized, native-rate mono audio including its recorded timing."""
        row = self.renders[render_id]
        if row.kind == "historical_scene" and not allow_historical:
            raise ValueError("Historical scene is test-only and requires explicit access")
        # Verify the actual played waveform as well as its recorded result.
        self.inputs[row.input_id].read()
        audio = row.audio.read()
        if row.kind == "verified_reamp" and row.capture["route"] == DIGITAL_ROUTE:
            capture = row.capture
            raw = inside(self.root, capture["raw_stereo"])
            if sha256(raw) != capture["raw_stereo_sha256"]:
                raise ValueError("Raw stereo capture hash mismatch")
            with AudioFile(str(raw)) as stream:
                start = capture["crop_start_frame"]
                if (stream.samplerate != SAMPLE_RATE or stream.num_channels != 2
                    or start + row.audio.frames > stream.frames):
                    raise ValueError("Raw stereo capture metadata mismatch")
                stream.seek(start)
                stereo = np.asarray(stream.read(row.audio.frames), dtype=np.float32)
            if capture["channel_reduction"] == "identical_left":
                if not np.array_equal(stereo[0], stereo[1]):
                    raise ValueError("Stereo channels are not identical")
                expected = stereo[:1]
            else:
                expected = np.mean(stereo, axis=0, keepdims=True, dtype=np.float32)
            if not np.array_equal(audio, expected):
                raise ValueError("Digital mono waveform does not match raw capture")
        return audio
