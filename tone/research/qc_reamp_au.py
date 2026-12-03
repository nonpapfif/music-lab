"""Render an explicit AU parameter receipt offline; never drive connected hardware."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from pedalboard import load_plugin  # type: ignore[attr-defined]
from pedalboard.io import AudioFile

from quad_cortex.reamp_dataset import SAMPLE_RATE, AudioAsset, ReampDataset, sha256

COMPONENTS = Path("/Library/Audio/Plug-Ins/Components")
PLUGINS = ("Nolly", "Cory Wong", "Tim Henson", "John Mayer")


def readback(plugin: Any) -> dict[str, str]:
    return {key: str(getattr(plugin, key)) for key in plugin.parameters}


def render(
    request: dict[str, Any], input_asset: AudioAsset, destination: Path
) -> dict[str, Any]:
    name = request["plugin"]
    if name not in PLUGINS:
        raise ValueError("Unsupported Archetype")
    component = COMPONENTS / f"Archetype {name} X.component"
    settings = request["settings"]
    if not settings or request["input_sha256"] != input_asset.sha256:
        raise ValueError("Missing settings or waveform identity mismatch")
    for path in (destination, destination.with_suffix(".json")):
        if path.exists():
            raise FileExistsError(path)
    plugin: Any = load_plugin(str(component))
    for key, value in settings.items():
        if key not in plugin.parameters:
            raise ValueError(f"Unknown AU parameter: {key}")
        setattr(plugin, key, value)
    for key, value in settings.items():
        actual = getattr(plugin, key)
        if isinstance(value, bool):
            matches = (actual == value)
        elif isinstance(value, (float, int)):
            matches = abs(float(actual) - float(value)) < 0.05
        else:
            matches = str(actual) == value
        if not matches:
            raise ValueError(f"AU readback mismatch: {key}: {actual} != {value}")
    before = readback(plugin)
    x = input_asset.read()
    result = np.asarray(plugin(np.repeat(x, 2, axis=0), SAMPLE_RATE, reset=True),
                        dtype=np.float32)
    if (result.ndim != 2 or result.shape[0] not in (1, 2)
        or result.shape[1] != input_asset.frames or not np.isfinite(result).all()):
        raise ValueError("Unexpected AU render output")
    after = readback(plugin)
    if before != after:
        raise ValueError("AU parameter state changed during render")
    mono = np.mean(result, axis=0, keepdims=True, dtype=np.float32)
    if not float(np.max(np.abs(mono))) > 0.0:
        raise ValueError("Silent AU render")
    # Never normalize the render, so input/output level relationships remain measurable.
    with AudioFile(str(destination), "w", SAMPLE_RATE, 1, bit_depth=32) as stream:
        stream.write(mono)
    side = (result[0] - result[-1])*.5
    return dict(
        request=request, readbacks=after, component=str(component),
        component_info_sha256=sha256(component / "Contents/Info.plist"),
        audio_path=str(destination), audio_sha256=sha256(destination),
        audio_frames=mono.shape[1], raw_channels=result.shape[0],
        mono_peak=float(np.max(np.abs(mono))), mono_rms=float(np.sqrt(np.mean(mono**2))),
        side_rms=float(np.sqrt(np.mean(side**2))),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    asset = ReampDataset(args.manifest).inputs[request["input_id"]]
    receipt = render(request, asset, args.output)
    args.output.with_suffix(".json").write_text(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
