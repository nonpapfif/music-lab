"""Tune on predeclared split, freeze settings, then evaluate the test split."""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from acoustic.note_model import BasicPitch
from musiccopy.runtime import assets_root

from . import basic, metrics, tsumugi


def summary(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {
        "items": len(rows),
        "onset_f1_mean": statistics.mean(r["onset"]["f1"] for r in rows),
        "onset_f1_sd": statistics.stdev(r["onset"]["f1"] for r in rows) if len(rows) > 1 else 0,
        "offset_f1_mean": statistics.mean(r["offset"]["f1"] for r in rows),
        "offset_f1_sd": statistics.stdev(r["offset"]["f1"] for r in rows) if len(rows) > 1 else 0,
        "octave_errors": sum(r["octave_errors"] for r in rows),
        "pitch_class_errors": sum(r["pitch_class_errors"] for r in rows),
        "reference_count": sum(r["reference_count"] for r in rows),
        **(
            {"tab_f1_mean": statistics.mean(r.get("tab", {"f1": 0})["f1"] for r in rows)}
            if any("tab" in r for r in rows)
            else {}
        ),
    }


def candidates(model: str) -> list[str]:
    if model == "basic":
        return [s.name for s in basic.grid()]
    if model == "tsumugi":
        return ["0.0", "-0.5", "0.5"]
    return ["default"]


def spans(notes: list[Any]) -> list[dict[str, Any]]:
    return [asdict(n) for n in notes]


def run_item(
    model: str, item: dict[str, Any], settings: list[str], runner: Any, output: Path
) -> list[dict[str, Any]]:
    directory = output / item["id"]
    directory.mkdir(parents=True, exist_ok=True)
    source = Path(item["source"])
    target = directory / "scores.json"
    if target.exists():
        previous = json.loads(target.read_text())
        if [r["setting"] for r in previous] == settings:
            return previous
    rows = []
    if model == "basic":
        activity, attacks, samples, default = basic.activations(runner, source)
        np.savez_compressed(directory / "activations.npz", activity=activity, attacks=attacks)
        variants = {s.name: s for s in basic.grid()}
    for setting in settings:
        if model == "basic":
            pred = spans(
                default
                if setting == basic.DEFAULT.name
                else basic.decode_frames(activity, attacks, samples, variants[setting])
            )
        elif model == "tsumugi":
            pred = runner.run(
                source, item["part"], directory / f"bias-{setting}.json", float(setting)
            )
        else:
            from musiccopy.transcription.transcribe_tabcnn import transcribe

            tab = directory / "tab"
            if (tab / "notes.json").exists():
                record = json.loads((tab / "notes.json").read_text())
            else:
                record = transcribe(
                    source,
                    assets_root() / "models/transcription/tabcnn-gpfx/tabcnn-gpfx.onnx",
                    tab,
                    0.0,
                    item["duration"],
                )
            pred = [
                {
                    "start": n["start_seconds"],
                    "end": n["end_seconds"],
                    "pitch": n["pitch"],
                    "string": n["string"],
                    "fret": n["fret"],
                }
                for n in record["notes"]
            ]
        pred = [
            {**n, "end": min(n["end"], item["duration"])}
            for n in pred
            if 0 <= n["start"] < min(n["end"], item["duration"])
        ]
        if model == "basic":
            (directory / f"{setting}.json").write_text(json.dumps(pred))
        ref = item["reference"]
        result = metrics.score(ref, pred)
        rows.append(
            {
                "id": item["id"],
                "split": item["split"],
                "dataset": item["dataset"],
                "part": item["part"],
                "setting": setting,
                **result,
            }
        )
    target.write_text(json.dumps(rows, indent=2) + "\n")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("dataset", choices=["guitarset", "slakh", "slakh-keys", "slakh-synth"])
    parser.add_argument("model", choices=["basic", "tsumugi", "tabcnn"])
    args = parser.parse_args()
    manifest = json.loads((args.root / f"{args.dataset}-manifest.json").read_text())
    manifest = [i for i in manifest if args.model != "tabcnn" or i["part"] == "guitar"]
    output = args.root / "runs" / args.dataset / args.model
    output.mkdir(parents=True, exist_ok=True)
    runner = (
        BasicPitch()
        if args.model == "basic"
        else (tsumugi.Runner() if args.model == "tsumugi" else None)
    )
    settings = candidates(args.model)
    rows = []
    selections = {}
    for part, items in itertools.groupby(
        sorted(manifest, key=lambda i: ("guitar", "keyboard", "bass").index(i["part"])),
        key=lambda i: i["part"],
    ):
        group = list(items)
        tune = [i for i in group if i["split"] == "tune"]
        test = [i for i in group if i["split"] == "test"]
        tuning_rows = []
        for item in tune:
            tuning_rows.extend(run_item(args.model, item, settings, runner, output))
            print(f"{args.model} {item['id']} tune finished", flush=True)
        scores = {s: summary([r for r in tuning_rows if r["setting"] == s]) for s in settings}
        # Select by onset+pitch F1; onset+offset breaks ties, then prefer default.
        best = max(
            settings,
            key=lambda s: (
                scores[s]["onset_f1_mean"],
                scores[s]["offset_f1_mean"],
                s == settings[0],
            ),
        )
        selections[part] = {"default": settings[0], "selected": best, "tuning": scores}
        (output / "selections.json").write_text(json.dumps(selections, indent=2))
        rows.extend(tuning_rows)
        for item in test:
            rows.extend(
                run_item(args.model, item, list(dict.fromkeys([settings[0], best])), runner, output)
            )
            print(f"{args.model} {item['id']} test finished", flush=True)
    (output / "per-item.json").write_text(json.dumps(rows, indent=2))
    results = {}
    for part, selection in selections.items():
        for split in ("tune", "test"):
            for name in dict.fromkeys([selection["default"], selection["selected"]]):
                selected = [
                    r
                    for r in rows
                    if r["part"] == part and r["split"] == split and r["setting"] == name
                ]
                results[f"{part}/{split}/{name}"] = summary(selected)
    (output / "summary.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
