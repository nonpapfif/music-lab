"""Build and describe Quad Cortex chains for both catalog entry points."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

CHAINS = {
    0: ("US DLX 65 Reissue", "112 US DLX Black C12K 00s"),
    1: ("Brit 2203", "212 Zila Fatboy V30 '02"),
    2: ("CA Duo Ch3 Vintage", "212 CA Recto V30 ’98"),
    3: ("CA Duo Ch3 Modern", "212 CA Recto V30 ’98"),
}


def load_catalog(path: Path) -> list[dict[str, Any]]:
    devices: list[dict[str, Any]] = json.loads(path.read_text())["devices"]
    return devices


def add_native_chain(
    amp_index: int,
    controls: dict[str, float],
    title: str,
    room: str,
    echo: str,
    include_boost: bool,
    *,
    chains: dict[int, tuple[str, str]],
    cortex_labels: dict[str, str],
    observed_controls: dict[str, Any],
    normalize_observed_controls: bool,
) -> dict[str, Any]:
    amp, cab = chains[amp_index]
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
        if name in cortex_labels:
            block["cortex_control_name"] = cortex_labels[name]
        if name in observed_controls:
            names = observed_controls[name]
            block["observed_control_names"] = tuple(names) if normalize_observed_controls else names
    return {
        "name": title,
        "blocks": blocks,
        "settings_scale": "knob_position_0_to_10",
        "device_parameter_ranges_verified": False,
    }


def describe_chain(
    path: Path,
    rows: list[dict[str, Any]],
    *,
    catalog: list[dict[str, Any]],
    setup_text: dict[str, Any],
    cortex_labels: dict[str, str],
    require_observed_mics: bool,
) -> None:
    ranked = sorted(catalog, key=lambda e: e["kind"] != "device" or bool(e["required_plugin"]),
                    reverse=True)
    devices = {entry["name"]: entry for entry in ranked}
    text = list(setup_text["instructions"])
    for row in rows:
        signal_path = " → ".join(
            block.get("cortex_control_name", block["name"]) for block in row["blocks"]
        )
        text.extend([f"## {row['name']}", signal_path])
        if check := row.get("hardware_check"):
            text.append(setup_text["saved_recalled"].format(**check))
        blocks = []
        for block in row["blocks"]:
            device = devices[block["name"]]
            if device["kind"] != "device" or device["required_plugin"]:
                raise ValueError(f"Expected a native device: {block['name']}")
            details = device.get("official_basis")
            title = block.get("cortex_control_name", block["name"])
            if block.get("cortex_control_name"):
                title += f" · {setup_text['official_name']} {block['name']}"
            if details:
                title += f" · {details}"
            tags = list(
                dict.fromkeys(
                    str(match["tone"]) for match in device["sheet_matches"] if match.get("tone")
                )
            )
            if tags:
                title += f" · {setup_text['sheet_tone']} " + ", ".join(tags)
            controls = ", ".join(
                f"{key.upper()} {value:.1f} / 10" for key, value in block["settings"].items()
            )
            if controls:
                title += f" · {controls}"
            if block["name"] in cortex_labels and (
                require_observed_mics or setup_text.get("observed_mics")
            ):
                title += f" · {setup_text['observed_mics']}"
            if controls and block.get("observed_control_names"):
                title += f" · {setup_text['observed_controls']}"
            blocks.append(f"- {title} ([Neural DSP]({device['source_url']}))")
        text.append("\n".join(blocks))
    path.write_text("\n\n".join(text) + "\n")
