"""Evaluate a common guitar setting and a published Slakh bass-label correction."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from acoustic.media import decode

from . import basic, metrics
from .evaluate import summary


def prediction(root: Path, item: dict[str, Any], setting: str) -> list[dict[str, Any]]:
    folder = root / "runs" / item["dataset"] / "basic" / item["id"]
    path = folder / f"{setting}.json"
    if path.exists():
        return json.loads(path.read_text())
    config = next(s for s in basic.grid() if s.name == setting)
    with np.load(folder / "activations.npz") as arrays:
        notes = basic.decode_frames(
            arrays["activity"], arrays["attacks"], len(decode(Path(item["source"]))), config
        )
    return [
        {**asdict(n), "end": min(n.end, item["duration"])}
        for n in notes
        if 0 <= n.start < min(n.end, item["duration"])
    ]


def sounding_reference(item: dict[str, Any]) -> list[dict[str, Any]]:
    # YourMT3's Slakh preprocessing documents octave-transposed bass patches.
    # Match its metadata-based rule rather than using model predictions as labels.
    source = Path(item["original_source"])
    metadata = yaml.safe_load((source.parent.parent / "metadata.yaml").read_text())
    plugin = metadata["stems"][source.stem]["plugin_name"]
    shift = -12 if 32 <= item["program"] <= 39 and plugin != "scarbee_jay_bass_slap_both.nkm" else 0
    return [{**n, "pitch": n["pitch"] + shift} for n in item["reference"]]


def row(
    item: dict[str, Any], setting: str, ref: list[dict[str, Any]], pred: list[dict[str, Any]]
) -> dict[str, Any]:
    return {
        "id": item["id"],
        "dataset": item["dataset"],
        "part": item["part"],
        "split": item["split"],
        "setting": setting,
        **metrics.score(ref, pred),
    }


def select(scores: dict[str, dict[str, float]], default: str) -> str:
    return max(
        scores,
        key=lambda s: (scores[s]["onset_f1_mean"], scores[s]["offset_f1_mean"], s == default),
    )


def common_setting(root: Path, part: str, datasets: tuple[str, str]) -> dict[str, Any]:
    groups = {
        ds: [i for i in json.loads((root / f"{ds}-manifest.json").read_text()) if i["part"] == part]
        for ds in datasets
    }
    selections = {
        ds: json.loads((root / "runs" / ds / "basic/selections.json").read_text())[part]
        for ds in groups
    }
    # Equal weight to the two tune-domain macro averages; no test scores in selection.
    tuning = {
        cfg.name: {
            metric: sum(s["tuning"][cfg.name][metric] for s in selections.values()) / len(groups)
            for metric in ("onset_f1_mean", "offset_f1_mean")
        }
        for cfg in basic.grid()
    }
    best = select(tuning, basic.DEFAULT.name)
    output = {"setting": best, "tuning": tuning}
    (root / f"common-{part}-selection.json").write_text(json.dumps(output, indent=2))
    rows = [
        row(item, setting, item["reference"], prediction(root, item, setting))
        for items in groups.values()
        for item in items
        if item["split"] == "test"
        for setting in dict.fromkeys([basic.DEFAULT.name, best])
    ]
    (root / f"common-{part}-per-item.json").write_text(json.dumps(rows, indent=2))
    output["test"] = {
        f"{ds}/{setting}": summary(
            [r for r in rows if r["dataset"] == ds and r["setting"] == setting]
        )
        for ds in groups
        for setting in dict.fromkeys([basic.DEFAULT.name, best])
    }
    return output


def sounding_bass(root: Path) -> dict[str, Any]:
    items = [
        i for i in json.loads((root / "slakh-manifest.json").read_text()) if i["part"] == "bass"
    ]
    tuning = {}
    for cfg in basic.grid():
        tuning[cfg.name] = summary(
            [
                row(i, cfg.name, sounding_reference(i), prediction(root, i, cfg.name))
                for i in items
                if i["split"] == "tune"
            ]
        )
    best = select(tuning, basic.DEFAULT.name)
    (root / "sounding-bass-basic-selection.json").write_text(
        json.dumps({"setting": best, "tuning": tuning}, indent=2)
    )
    rows = [
        row(i, setting, sounding_reference(i), prediction(root, i, setting))
        for i in items
        if i["split"] == "test"
        for setting in dict.fromkeys([basic.DEFAULT.name, best])
    ]
    (root / "sounding-bass-basic-per-item.json").write_text(json.dumps(rows, indent=2))
    return {
        "setting": best,
        "tuning": tuning,
        "test": {
            setting: summary([r for r in rows if r["setting"] == setting])
            for setting in dict.fromkeys([basic.DEFAULT.name, best])
        },
    }


def keyboard_families(root: Path) -> dict[str, Any]:
    items = [
        i
        for ds in ("slakh-keys", "slakh-synth")
        for i in json.loads((root / f"{ds}-manifest.json").read_text())
    ]
    groups = {
        "keys": [i for i in items if i["program"] // 8 in (0, 2)],
        "synth": [i for i in items if i["program"] // 8 in (10, 11)],
    }
    output: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for family, group in groups.items():
        tuning = {
            cfg.name: summary(
                [
                    row(i, cfg.name, i["reference"], prediction(root, i, cfg.name))
                    for i in group
                    if i["split"] == "tune"
                ]
            )
            for cfg in basic.grid()
        }
        best = select(tuning, basic.DEFAULT.name)
        output[family] = {"setting": best, "tuning": tuning}
    (root / "keyboard-families-selection.json").write_text(json.dumps(output, indent=2))
    for family, group in groups.items():
        best = output[family]["setting"]
        family_rows = [
            {
                **row(i, setting, i["reference"], prediction(root, i, setting)),
                "family": family,
                "program": i["program"],
            }
            for i in group
            if i["split"] == "test"
            for setting in dict.fromkeys([basic.DEFAULT.name, best])
        ]
        rows.extend(family_rows)
        output[family]["test"] = {
            setting: summary([r for r in family_rows if r["setting"] == setting])
            for setting in dict.fromkeys([basic.DEFAULT.name, best])
        }
    (root / "keyboard-families-per-item.json").write_text(json.dumps(rows, indent=2))
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "mode", choices=["common-guitar", "common-keyboard", "keyboard-families", "sounding-bass"]
    )
    args = parser.parse_args()
    if args.mode == "common-guitar":
        output = common_setting(args.root, "guitar", ("guitarset", "slakh"))
    elif args.mode == "common-keyboard":
        output = common_setting(args.root, "keyboard", ("slakh-keys", "slakh-synth"))
    elif args.mode == "keyboard-families":
        output = keyboard_families(args.root)
    else:
        output = sounding_bass(args.root)
    (args.root / f"{args.mode}-summary.json").write_text(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
