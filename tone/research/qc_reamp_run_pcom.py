"""Characterize an inspected Cory Wong or Tim Henson QC amp against its installed AU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from pedalboard import load_plugin  # type: ignore[attr-defined]
from pedalboard.io import AudioFile

from quad_cortex.qc_catalog import load_catalog
from quad_cortex.reamp_dataset import ReampDataset
from research.qc_reamp_au import COMPONENTS, render
from research.qc_reamp_logic import record
from research.qc_reamp_logic_dataset import register, score
from research.qc_reamp_metrics import loopback
from research.qc_reamp_run_nolly import GRID, grid_call

FAMILIES = {
    "cory-clean": ("Cory Wong", "Clean", "the_clean_machine_", None),
    "cory-snob": ("Cory Wong", "Snob", "the_amp_snob_", None),
    "cory-funk": ("Cory Wong", "Funk", "d_i_funk_console_", None),
    "tim-roses": ("Tim Henson", "Roses", "roses_amp_", None),
    "tim-cherubs-i": ("Tim Henson", "Cherubs", "cherubs_amp_", "Channel I"),
    "tim-cherubs-ii": ("Tim Henson", "Cherubs", "cherubs_amp_", "Channel II"),
    "tim-pink": ("Tim Henson", "Pink", "pink_amp_", None),
}
TIM_CATALOG_NAMES = {
    "tim-roses": "Acoustic Amp", "tim-cherubs-i": "Crunch Amp Ch1",
    "tim-cherubs-ii": "Crunch Amp Ch2", "tim-pink": "Lead Amp",
}


EDITOR_NAMES = {
    "cory-clean": "Cory Wong The Clean Machine",
    "cory-snob": "Cory Wong The Amp Snob",
    "cory-funk": "Cory Wong D.I. Funk Console",
    "tim-roses": "Tim Henson Acoustic",
    "tim-cherubs-i": "Tim Henson Crunch Ch1",
    "tim-cherubs-ii": "Tim Henson Crunch Ch2",
    "tim-pink": "Tim Henson Lead",
}


def validate_identity(family: str, editor: str, catalog_name: str,
                      settings: dict[str, Any] | None = None) -> None:
    name, mode, prefix, channel = FAMILIES[family]
    if (editor != EDITOR_NAMES[family]
        or catalog_name != TIM_CATALOG_NAMES.get(family, editor)):
        raise ValueError("PCOM family, editor and catalog identity mismatch")
    matches = [row for row in load_catalog()
               if row["name"] == catalog_name
               and row["required_plugin"] == f"Archetype: {name} X"]
    if len(matches) != 1:
        raise ValueError("PCOM catalog identity is not unique")
    if settings is not None and (settings.get("amp_type") != mode
                                 or (channel is not None
                                     and settings.get(prefix + "channel") != channel)):
        raise ValueError("PCOM AU amp or channel mapping mismatch")


def base_request(plugin: Any) -> dict[str, Any]:
    values: dict[str, Any] = {key: False for key in plugin.parameters
                              if key.endswith("_active")}
    values.update(input_gain=0., output_gain=0., transpose="0 st",
                  active_amp_section=True, active_cab_section=False)
    for key in ("active_pre_fx_section", "active_post_fx_section", "active_eq_section"):
        if key in plugin.parameters:
            values[key] = True
    for key in ("amp_cab_linked", "active_wah_section", "active_multivoicer_section"):
        if key in plugin.parameters:
            values[key] = False
    return values


def mapping(plugin: Any, family: str, qc: dict[str, str]) -> dict[str, Any]:
    _, mode, prefix, channel = FAMILIES[family]
    values = base_request(plugin)
    values["amp_type"] = mode
    if channel is not None:
        values[prefix + "channel"] = channel
    aliases = {
        "mid": "middle", "tubesat": "tube_sat", "lowsfreq": "lows_freq",
        "midsfreq": "mids_freq", "highsfreq": "highs_freq", "compattack": "comp_attack",
        "attack": "comp_attack",
        "highpass": "high_pass", "lowpass": "low_pass",
    }
    for name, raw in qc.items():
        key = prefix + aliases.get(name, name)
        if key not in plugin.parameters:
            raise ValueError(f"No exact AU parameter mapping for {name!r} ({key})")
        p = plugin.parameters[key]
        if name == "output":
            if abs(float(raw)) >= .049 or p.min_value != 0. or p.max_value != 100.:
                raise ValueError("Unexpected amp output units")
            values[key] = 50.
        elif isinstance(p.min_value, bool):
            if raw not in ("On", "Off"):
                raise ValueError(f"Unexpected Boolean value: {name}={raw}")
            values[key] = raw == "On"
        elif p.min_value == 0. and p.max_value == 100.:
            number = float(raw)
            if not 0. <= number <= 10.:
                raise ValueError(f"Unexpected 0–10 QC control: {name}={raw}")
            values[key] = round(number * 10., 4)
        elif p.min_value is not None and p.max_value is not None:
            if name.endswith("freq") and raw.endswith(" kHz"):
                number = float(raw.removesuffix(" kHz")) * 1000
            elif name.endswith("freq") and raw.endswith(" Hz"):
                number = float(raw.removesuffix(" Hz"))
            else:
                number = float(raw)
            if not float(p.min_value) <= number <= float(p.max_value):
                raise ValueError(f"Out of AU range: {name}={raw}")
            # Frequencies and EQ gains retain their actual displayed units.
            values[key] = number
        elif raw in p.valid_values:
            values[key] = raw
        else:
            raise ValueError(f"Unproved unit/choice mapping: {name}={raw}")
    return values


def points(qc: dict[str, str]) -> list[tuple[str, tuple[str, ...]]]:
    axes = [name for name in ("gain", "volume", "tubesat") if name in qc]
    if len(axes) != 1:
        raise ValueError(f"Unproved drive axis: {axes}")
    axis = axes[0]
    if "bass" in qc and "treble" in qc:
        return [(name, (f"{axis}={gain}", f"bass={bass}", f"treble={treble}"))
                for name, gain, bass, treble in GRID[:-1]]
    if "lows" in qc and "highs" in qc:
        return [
            ("low", (f"{axis}=2", "lows=0", "highs=0")),
            ("mid", (f"{axis}=5", "lows=0", "highs=0")),
            ("high", (f"{axis}=8", "lows=0", "highs=0")),
            ("dark", (f"{axis}=5", "lows=3", "highs=-3")),
            ("bright", (f"{axis}=5", "lows=-3", "highs=3")),
        ]
    return [(name, (f"{axis}={gain}",)) for name, gain, _, _ in GRID[:3]]


def calibration(root: Path, name: str, base: dict[str, Any], output: Path) -> int:
    marker = ReampDataset(root / "dataset-v1/manifest.json").inputs["loopback-marker"]
    if not output.exists():
        settings = dict(base, active_amp_section=False)
        result = render(dict(plugin=name, input_id="loopback-marker",
                             input_sha256=marker.sha256, settings=settings), marker, output)
        output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    with AudioFile(str(output)) as stream:
        measured = loopback(marker.read().flatten().astype(np.float64),
                            stream.read(stream.frames).flatten().astype(np.float64))
    if measured["correlation"] < .95 or measured["peak_dbfs"] >= -.01:
        raise ValueError(f"AU bypass not verified: {measured}")
    output.with_name(output.stem + "-metrics.json").write_text(
        json.dumps(measured, indent=2) + "\n")
    return int(measured["latency_frames"])


def run(root: Path, family: str, model: str, skip: set[str], select_first: bool,
        sidebar_label: str | None = None, sidebar_occurrence: int | None = None) -> None:
    catalog_name = TIM_CATALOG_NAMES.get(family, model)
    validate_identity(family, model, catalog_name)
    resume = root / "resume-20261205"
    helper = resume / "qc-reamp-grid"
    project = resume / "Logic QC Sweep2.logicx"
    dataset_root = root / "digital-v1"
    source = json.loads((resume / "logic-sweep-stimulus.json").read_text())
    name, _, _, _ = FAMILIES[family]
    plugin: Any = load_plugin(str(COMPONENTS / f"Archetype {name} X.component"))
    selection = resume / "sweep" / f"{family}-selection"
    selection.mkdir(parents=True, exist_ok=False)
    fields: tuple[str, ...] = (f"--sidebar-label={sidebar_label}",) if sidebar_label else ()
    if sidebar_occurrence is not None:
        fields += (f"--sidebar-occurrence={sidebar_occurrence}",)
    initial = grid_call(root, helper, selection, model, "select" if select_first else "read",
                        fields)
    validate_identity(family, initial["name"], catalog_name)
    base = base_request(plugin)
    latency = calibration(root, name, base, resume / f"{name.lower().replace(' ', '-')}-bypass.wav")
    cases = points(initial["parameters"])
    (selection / "plan.json").write_text(json.dumps({
        "model": model, "plugin": name, "initial_readback": initial,
        "au_mapping": mapping(plugin, family, initial["parameters"]),
        "points": cases, "au_bypass_latency": latency,
        "note": "0–10 to 0–100 nominal dial-position mapping; amp output 50% versus 0 dB."
    }, indent=2) + "\n")
    for point, knobs in cases:
        if point in skip:
            continue
        setting = f"{family}-{point}"
        target = resume / "sweep" / setting
        target.mkdir(parents=True, exist_ok=False)
        before = grid_call(root, helper, target, model, "set", knobs)
        validate_identity(family, before["name"], catalog_name)
        settings = mapping(plugin, family, before["parameters"])
        validate_identity(family, before["name"], catalog_name, settings)
        _, mode, prefix, channel = FAMILIES[family]
        plugin.amp_type = mode
        if str(plugin.amp_type) != mode:
            raise ValueError("PCOM AU amp readback mismatch")
        if channel is not None:
            setattr(plugin, prefix + "channel", channel)
            if str(getattr(plugin, prefix + "channel")) != channel:
                raise ValueError("PCOM AU channel readback mismatch")
        (target / "mapping.json").write_text(json.dumps({
            "model": model, "qc": before["parameters"], "au": settings,
        }, indent=2) + "\n")
        print(f"Start {setting}", flush=True)
        record(project, target / "take", source["sha256"], source["frames"])
        after = grid_call(root, helper, target, model, "read")
        validate_identity(family, after["name"], catalog_name, settings)
        take = json.loads((target / "take/logic-take.json").read_text())
        rows = register(dataset_root, setting, take, [before], [after],
                        catalog_names=[catalog_name],
                        catalog_plugin=f"Archetype: {name} X")
        dataset = ReampDataset(dataset_root / "manifest.json")
        for key, asset in dataset.inputs.items():
            output = target / f"{key}-au.wav"
            result = render(dict(plugin=name, input_id=key, input_sha256=asset.sha256,
                                 settings=settings), asset, output)
            output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
        result = score(dataset_root, setting, target, latency)
        print(f"Captured {len(rows)} rows: {setting}: {result['P1-8s-logic24']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("family", choices=tuple(FAMILIES))
    parser.add_argument("model")
    parser.add_argument("--skip", action="append", default=[])
    parser.add_argument("--select-first", action="store_true")
    parser.add_argument("--sidebar-label")
    parser.add_argument("--sidebar-occurrence", type=int, choices=(1, 2))
    args = parser.parse_args()
    if args.sidebar_label and not args.select_first:
        parser.error("--sidebar-label requires --select-first")
    if args.sidebar_occurrence is not None and not args.sidebar_label:
        parser.error("--sidebar-occurrence requires --sidebar-label")
    run(args.root, args.family, args.model, set(args.skip), args.select_first,
        args.sidebar_label, args.sidebar_occurrence)


if __name__ == "__main__":
    main()
