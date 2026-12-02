"""Build native Quad Cortex chains and Nolly X presets."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from neural_preset import load, write_preset

from .qc_catalog import add_native_chain
from .tone_common import shifted

QC_PRESETS = Path(os.environ.get(
    "QC_SAVED_PRESETS", str(Path(__file__).with_name("local-data") / "kick-back-presets.json")
)).expanduser()


def build_nolly(source: Path, target: Path, edits: dict[str, str]) -> None:
    write_preset(load(source, "nolly-x"), target, edits)


def guitar_chains(
    label: str,
    tone: dict[str, str],
    high: float,
    dynamics: float,
    profile: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    gain = tone.get("gain")
    bright = tone.get("brightness", "")
    weight = tone.get("weight", "")
    specs: list[dict[str, Any]] = (
        list(profile["guitar"].values()) if profile else [{"name": label, "settings": {}}]
    )
    presets = {}
    if profile and profile["title"] == "KICK BACK" and not tone:
        presets = json.loads(QC_PRESETS.read_text())
    rows = []
    for spec in specs:
        check = presets.get(spec["name"])
        saved = spec["settings"]
        saved_amp = int(saved.get("selectedAmp", 1))
        if gain or not profile:
            amp, amount = {
                "clean": (0, 2.5),
                "light": (1, 3.2),
                "medium": (1, 4.9),
                "heavy": (2, 6.0),
            }[gain or ("light" if dynamics > 10 else "medium")]
        else:
            amp, amount = saved_amp, None
        prefix = ("clean", "crunch", "rhythm", "lead")[saved_amp]
        controls = {
            key: round(float(saved[prefix + key]) * 10, 1)
            for key in ("Gain", "Bass", "Mid", "Treble", "Presence")
            if amp == saved_amp and prefix + key in saved
        }
        if check:
            controls["Master"] = check["amp_master"]
        if amount is not None:
            controls["Gain"] = amount
        if bright or not profile:
            controls["Treble"] = round(
                10 * shifted(0.52, {"dark": -0.13, "bright": 0.14}.get(bright, high - 0.1)), 1
            )
        if weight or not profile:
            controls["Bass"] = {"thin": 3.2, "full": 6.5}.get(weight, 4.6)
        chain = add_native_chain(
            amp,
            controls,
            spec["name"],
            tone.get("space", ""),
            tone.get("echo", ""),
            include_boost=bool(profile and amp == 1 and not gain),
        )
        if check:
            chain["hardware_check"] = check
        rows.append(chain)
    return rows
