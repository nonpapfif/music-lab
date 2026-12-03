"""Score a frozen guitar FX artifact on labelled real instrument recordings."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from research.guitar_fx_round3 import assess, measure, with_gain_probe

GROUPS = {
    "BluesDriver": ("drive", "overdrive"), "TubeScreamer": ("drive", "overdrive"),
    "RAT": ("drive", "distortion"), "Chorus": ("modulation", "chorus"),
    "Phaser": ("modulation", "phaser"), "Flanger": ("modulation", "flanger"),
    "Tremolo": ("modulation", "tremolo"), "Vibrato": ("modulation", "vibrato"),
    "Digital-Delay": ("delay", "on"), "TapeEcho": ("delay", "on"),
    "Sweep-Echo": ("delay", "on"), "Feedback Delay": ("delay", "on"),
    "Slapback Delay": ("delay", "on"), "Hall-Reverb": ("reverb", "hall"),
    "Plate-Reverb": ("reverb", None), "Spring-Reverb": ("reverb", None),
    "Reverb": ("reverb", None), "Distortion": ("drive", "distortion"),
    "Overdrive": ("drive", "overdrive"), "Clean": ("none", None),
    "No Effect": ("none", None), "NoFX": ("none", None),
    "No Effect (unprocessed notes/sounds)": ("none", None),
}


def group(label: str) -> tuple[str, str | None]:
    key = re.sub(r"[^a-z]", "", label.lower())
    for name, truth in GROUPS.items():
        if key == re.sub(r"[^a-z]", "", name.lower()):
            return truth
    if key in {"none", "unprocessed", "nofx", "clean", "noeffect", "eq", "equalizer"}:
        return "none", None
    raise ValueError(f"Unknown real effect: {label}")


def physical_values(params: dict[str, str], family: str) -> dict[str, float]:
    # Do not equate nominal analogue dial percentages with physical feedback/mix.
    # Accept explicit time or rate units in author annotations.
    out = {}
    for name, value in params.items():
        if not name or not value:
            continue
        key = name.lower()
        match = re.fullmatch(r"\s*([\d.]+)\s*(ms|s|Hz)\s*", value, re.I)
        if match:
            number, unit = float(match[1]), match[2].lower()
            if family == "delay" and key in {"delay", "delay time", "time"}:
                if unit in {"ms", "s"}:
                    out["delay_ms"] = number*(1000 if unit == "s" else 1)
            if family == "modulation" and key in {
                "frequency", "rate", "speed", "lfo rate", "modulation rate",
            } and unit == "hz":
                out["mod_rate_hz"] = number
        if family == "delay":
            percent = re.fullmatch(r"\s*([\d.]+)\s*%+\s*", value)
            if percent and key in {"feedback level", "feedback mix", "feedback"}:
                out["delay_feedback"] = float(percent[1])/100
            if percent and key in {"wet mix", "mix"}:
                out["delay_mix"] = float(percent[1])/100
            ratio = re.fullmatch(r"\s*([\d.]+):([\d.]+)\s*", value)
            if ratio and key == "mix" and float(ratio[1])+float(ratio[2]) > 0:
                out["delay_mix"] = float(ratio[2])/(float(ratio[1])+float(ratio[2]))
    return out


def real_row(item: dict[str, Any], dataset: str) -> dict[str, Any]:
    label = item["archive"] if dataset == "egfx" else item.get("effect_type") or item["category"]
    family, subtype = group(label)
    truth: dict[str, Any] = {f"presence_{k}": "on" if k == family else "none"
                             for k in ("drive", "modulation", "delay", "reverb")}
    for k in ("drive", "modulation", "delay", "reverb"):
        if k != family:
            truth[k] = "none"
    if subtype:
        truth[family] = subtype
    if dataset == "egfx":
        # Publisher table gives rate settings of 120 BPM, not measured echo time.
        if family == "delay":
            truth.update(delay_ms=500., nominal_feedback_dial=.6, nominal_mix_dial=.5)
        elif family == "modulation":
            truth["mod_rate_hz"] = 2.
    else:
        truth.update(physical_values(item.get("effect_params", {}), family))
    return dict(id=f"{dataset}:{item['name']}",
                source=f"{dataset}:{item.get('pickup', item['instrument'])}",
                path=item["path"], split="test", domain=dataset, truth=truth,
                original_label=label, metadata=item)


def main(root: Path, prior: Path, manifest: Path, dataset: str) -> None:
    v2 = with_gain_probe(json.loads((prior/"round2/models/selected-model.json").read_text()))
    detail = json.loads((root/"detail-model.json").read_text())
    items = json.loads(manifest.read_text())
    if not items or any(r["split"] != "test" for r in items):
        raise ValueError("Real dataset must be held out")
    if dataset == "marshall":
        # Same set of fixed excerpt offsets in each gain setting. This physical
        # amplifier is never involved in fitting; excerpts include guitar/bass.
        rows = [measure(dict(id=f"marshall:{item['name']}:{start}", path=item["path"],
                             start_s=start, source=f"marshall:{start}", split="test",
                             domain="marshall",
                             truth={"amp_gain_fraction": item["amp_gain_fraction"]}))
                for item in items for start in range(10, 281, 30)]
    else:
        rows = [measure(real_row(item, dataset)) for item in items]
    assess(root, rows, v2, detail, dataset)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("dataset", choices=("egfx", "idmt", "marshall"))
    args = parser.parse_args()
    main(args.root, args.prior, args.manifest, args.dataset)
