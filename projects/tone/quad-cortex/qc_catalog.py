"""Look up official Quad Cortex devices and write reproduction settings."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

CATALOG_PATH = Path(os.environ.get(
    "TONEDESK_QC_CATALOG", str(Path(__file__).with_name("reference") / "qc-devices.json")
)).expanduser()
SETUP_TEXT = json.loads(Path(__file__).with_name("qc_setup.json").read_text())
CORTEX_LABELS = {
    "212 Zila Fatboy V30 '02": "212 Zila Fatboy V30 02 (M)",
    "212 CA Recto V30 ’98": "212 CA Recto V30 98 (M)",
}
OBSERVED_CONTROLS = {
    "Green 808": ("OVERDRIVE", "TONE", "LEVEL"),
    "Brit 2203": ("GAIN", "BASS", "MID", "TREBLE", "PRESENCE", "MASTER", "OUTPUT"),
    "CA Duo Ch3 Vintage": ("GAIN", "BASS", "MID", "TREBLE", "PRESENCE", "MASTER", "OUTPUT"),
}
CHAINS = {
    0: ("US DLX 65 Reissue", "112 US DLX Black C12K 00s"),
    1: ("Brit 2203", "212 Zila Fatboy V30 '02"),
    2: ("CA Duo Ch3 Vintage", "212 CA Recto V30 ’98"),
    3: ("CA Duo Ch3 Modern", "212 CA Recto V30 ’98"),
}


def load_catalog() -> list[dict[str, Any]]:
    return json.loads(CATALOG_PATH.read_text())["devices"]


def add_native_chain(
    amp_index: int,
    controls: dict[str, float],
    title: str,
    room: str,
    echo: str,
    include_boost: bool,
) -> dict[str, Any]:
    amp, cab = CHAINS[amp_index]
    blocks = []
    if include_boost:
        blocks.append(
            {"name": "Green 808", "settings": {"Overdrive": 1.8, "Tone": 4.3, "Level": 6.5}}
        )
    blocks.extend([{"name": amp, "settings": controls}, {"name": cab, "settings": {}}])
    if echo == "on":
        blocks.append({"name": "Digital Delay", "settings": {}})
    if room in {"hall", "room"}:
        blocks.append({"name": room.title(), "settings": {}})
    for block in blocks:
        name = block["name"]
        if name in CORTEX_LABELS:
            block["cortex_control_name"] = CORTEX_LABELS[name]
        if name in OBSERVED_CONTROLS:
            block["observed_control_names"] = OBSERVED_CONTROLS[name]
    return {
        "name": title,
        "blocks": blocks,
        "settings_scale": "knob_position_0_to_10",
        "device_parameter_ranges_verified": False,
    }


def describe_chain(path: Path, rows: list[dict[str, Any]]) -> None:
    devices = {entry["name"]: entry for entry in load_catalog()}
    text = list(SETUP_TEXT["instructions"])
    for row in rows:
        signal_path = " → ".join(
            block.get("cortex_control_name", block["name"]) for block in row["blocks"]
        )
        text.extend([f"## {row['name']}", signal_path])
        if check := row.get("hardware_check"):
            text.append(SETUP_TEXT["saved_recalled"].format(**check))
        blocks = []
        for block in row["blocks"]:
            device = devices[block["name"]]
            if device["kind"] != "device" or device["required_plugin"]:
                raise ValueError(f"Expected a native device: {block['name']}")
            details = device.get("official_basis")
            title = block.get("cortex_control_name", block["name"])
            if block.get("cortex_control_name"):
                title += f" · {SETUP_TEXT['official_name']} {block['name']}"
            if details:
                title += f" · {details}"
            tags = list(
                dict.fromkeys(
                    str(match["tone"]) for match in device["sheet_matches"] if match.get("tone")
                )
            )
            if tags:
                title += f" · {SETUP_TEXT['sheet_tone']} " + ", ".join(tags)
            controls = ", ".join(
                f"{key.upper()} {value:.1f} / 10" for key, value in block["settings"].items()
            )
            if controls:
                title += f" · {controls}"
            if block["name"] in CORTEX_LABELS:
                title += f" · {SETUP_TEXT['observed_mics']}"
            if controls and block.get("observed_control_names"):
                title += f" · {SETUP_TEXT['observed_controls']}"
            blocks.append(f"- {title} ([Neural DSP]({device['source_url']}))")
        text.append("\n".join(blocks))
    path.write_text("\n\n".join(text) + "\n")
