"""Build and verify Mantra presets without opening the plugin."""

from __future__ import annotations

from pathlib import Path

from neural_preset import load, write_preset


def build_mantra(source: Path, target: Path, edits: dict[str, str]) -> None:
    preset = load(source, "mantra")
    if preset.field("reverbSize")[1] == "0" and "reverbSize" not in edits:
        edits = {**edits, "reverbSize": "1"}
    write_preset(preset, target, edits)
