"""Build and verify Mantra presets without opening the plugin."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from neural_preset import load, write_preset

DEFAULT_PRESET = Path("/Library/Audio/Presets/Neural DSP/Mantra/Default.xml")


def build_mantra(source: Path, target: Path, edits: dict[str, str]) -> None:
    preset = load(source, "mantra")
    if preset.field("reverbSize")[1] == "0":
        edits = {**edits, "reverbSize": "1"}
    write_preset(preset, target, edits)


def save_vocal(
    target: Path,
    label: str,
    tone: dict[str, str],
    high: float,
    reference_presets: dict[str, Path] | None = None,
) -> list[dict[str, Any]]:
    room = tone.get("space")
    bright = tone.get("brightness", "")
    weight = tone.get("weight", "")
    echo = tone.get("echo")
    edits = {}
    if room:
        edits["reverbActive"] = str(room != "dry").lower()
        edits["reverbAmountMain"] = {"dry": "0", "room": "0.18", "hall": "0.42"}[room]
        edits["reverbSize"] = {"dry": "1", "room": "1", "hall": "2"}[room]
    if echo:
        edits["delayActive"] = str(echo == "on").lower()
    sources = reference_presets if reference_presets is not None else {label: DEFAULT_PRESET}
    rows = []
    for name, source in sources.items():
        flags = {**edits}
        if reference_presets is None:
            flags.update(
                name=name,
                tuneActive="false",
                modulationActive="false",
                targetEQActive="false",
                outputGain="0",
                reverbActive=flags.get("reverbActive", "false"),
                delayActive=flags.get("delayActive", "false"),
            )
        preset = load(source, "mantra")
        if preset.field("reverbSize")[1] == "0":
            flags.setdefault("reverbSize", "1")
        if room == "dry" and not echo:
            flags["delayActive"] = "false"
        equalizer = {
            "EQBandHighShelf": float({"dark": -4, "bright": 4}.get(bright, (high - 0.1) * 12)),
            "EQBandLowShelf": float({"thin": -4, "full": 3}.get(weight, 0)),
        }
        for key, val in flags.items():
            preset.set(key, val)
        changed_bands = {}
        for band, gain in equalizer.items():
            if reference_presets is None or (bright if band == "EQBandHighShelf" else weight):
                node = next(node for node in preset.walk() if node.tag == band)
                node.set("EQGain", f"{gain:.2f}")
                changed_bands[band] = f"{gain:.2f}"
        path = target / f"{name}.xml"
        path.write_bytes(preset.encode())
        restored = load(path, "mantra")
        if any(restored.field(key)[1] != value for key, value in flags.items()):
            raise ValueError(f"{name} did not retain its Mantra settings.")
        for band, value in changed_bands.items():
            node = next(node for node in restored.walk() if node.tag == band)
            if node.field("EQGain")[1] != value:
                raise ValueError(f"{name} did not retain {band}.")
        rows.append({"file": path.name, "settings": flags, "eq_gain_db": changed_bands})
    return rows
