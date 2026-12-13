"""Build and verify Mantra presets without opening the plugin."""

from __future__ import annotations

from pathlib import Path

from neural_preset import load, write_preset


def shelf_band_settings() -> dict[str, int]:
    """Mantra 1.2.1 AU band flags are bypasses despite their Active labels."""
    return {f"EQ {name} Active": int(name != "High Shelf")
            for name in ("High Pass", "Low Shelf", "Band 1", "Band 2", "Band 3",
                         "Band 4", "Low Pass", "High Shelf")}


def harmony_controls(mode: int, tonic: int, interval: int) -> dict[str, float]:
    """Direct AU automation uses C=0; serialized Mantra preset keys use A=0."""
    return {"Scale": mode, "Key Root Note": tonic,
            "Voice 1 L Semitones": (interval + 12) / 24 if not mode else .5,
            "Voice 1 L Interval": (interval + 7) / 14 if mode else .5}


def build_mantra(source: Path, target: Path, edits: dict[str, str]) -> None:
    preset = load(source, "mantra")
    edits = dict(edits)
    # New Mantra templates mirror the global scale in the custom-scale node.
    # Keep both stored fields coherent; older templates have only the global one.
    if "scale" in edits and any(
        node.tag == "parameters" and "scale" in node.attrs for node in preset.walk()
    ):
        if "parameters.scale" in edits and edits["parameters.scale"] != edits["scale"]:
            raise ValueError("Conflicting Mantra scale edits")
        edits["parameters.scale"] = edits.pop("scale")
    if "parameters.scale" in edits and any(
        node.tag == "customScalesParameters" and "scale" in node.attrs for node in preset.walk()
    ):
        mirror = "customScalesParameters.scale"
        if mirror in edits and edits[mirror] != edits["parameters.scale"]:
            raise ValueError("Conflicting Mantra scale edits")
        edits[mirror] = edits["parameters.scale"]
    if preset.field("reverbSize")[1] == "0" and not any(
        key.rsplit(".", 1)[-1] == "reverbSize" for key in edits
    ):
        edits = {**edits, "reverbSize": "1"}
    write_preset(preset, target, edits)
