"""Host the installed MiniFreak V plugin for state validation and offline audio."""

import math
import plistlib
from pathlib import Path
from typing import Any

import numpy as np
from pedalboard import load_plugin  # type: ignore[attr-defined]
from pedalboard.io import AudioFile

from .presets import PLUGIN, Preset, unwrap_vstpreset, wrap_vstpreset


def load_native(preset: Preset, plugin_path: Path = PLUGIN) -> Any:
    plugin: Any = load_plugin(str(plugin_path))
    if plugin.name != "MiniFreak V" or not plugin.is_instrument:
        raise ValueError("Expected the MiniFreak V instrument")
    plugin.preset_data = wrap_vstpreset(preset.data, plugin.preset_data)
    # Arturia's controller state must be synchronized after loading component state.
    plugin.raw_state = plugin.raw_state
    loaded = Preset.parse(unwrap_vstpreset(plugin.preset_data))
    if loaded.name != preset.name:
        raise RuntimeError("The plugin did not load the requested preset")
    return plugin


def plugin_version(plugin_path: Path = PLUGIN) -> str:
    with (plugin_path / "Contents/Info.plist").open("rb") as handle:
        metadata = plistlib.load(handle)
    return str(metadata["CFBundleShortVersionString"])


def snapshot(plugin: Any) -> Preset:
    return Preset.parse(unwrap_vstpreset(plugin.preset_data))


def verify_changes(plugin: Any, changes: dict[str, float]) -> None:
    state = snapshot(plugin)
    for name, expected in changes.items():
        actual = state.values.get(name)
        if actual is None or not math.isclose(actual, expected, abs_tol=0.0002):
            raise RuntimeError(f"Plugin state mismatch: {name}: {actual} != {expected}")


def render(plugin: Any, destination: Path, note: int = 60) -> dict[str, Any]:
    if not 0 <= note <= 127:
        raise ValueError("MIDI note must be in [0, 127]")
    sample_rate = 48000
    events = [([0x90, note, 90], 0.5), ([0x80, note, 0], 2.5)]
    # Larger buffers produced silence with MiniFreak V 4.0.2 on this host.
    audio = plugin(events, duration=7.0, sample_rate=sample_rate, buffer_size=512, reset=True)
    if not np.isfinite(audio).all():
        raise RuntimeError("The plugin rendered non-finite audio")
    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    if peak < 1e-7:
        raise RuntimeError("The plugin rendered silence; no listening result was produced")
    gain = 0.25
    if peak * gain >= 1:
        raise RuntimeError("The preview would clip at the shared playback gain")
    with AudioFile(str(destination), "w", sample_rate, audio.shape[0], bit_depth=24) as output:
        output.write(audio * gain)
    return {
        "status": "rendered_not_listening_reviewed",
        "note": note,
        "velocity": 90,
        "note_on_seconds": 0.5,
        "note_off_seconds": 2.5,
        "duration_seconds": 7,
        "sample_rate": sample_rate,
        "buffer_size": 512,
        "playback_gain": gain,
        "raw_peak": peak,
        "raw_rms": rms,
        "file": destination.name,
    }
