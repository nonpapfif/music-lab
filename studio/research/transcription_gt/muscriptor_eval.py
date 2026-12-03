"""Evaluate the cached MuScriptor large model, without tempo/quantization changes."""

from __future__ import annotations

import argparse
import itertools
import json
import random
import time
from pathlib import Path
from typing import Any

from .evaluate import summary
from .metrics import score
from .prepare import digest

FAMILIES = {
    "guitar": ["acoustic_guitar", "clean_electric_guitar", "distorted_electric_guitar"],
    "bass": ["acoustic_bass", "electric_bass"],
    "keyboard": ["acoustic_piano", "electric_piano", "organ", "synth_lead", "synth_pad"],
}


def evaluate_item(
    item: dict[str, Any], model: Any, weight_hash: str, folder: Path
) -> dict[str, Any]:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "notes.json"
    if path.exists():
        receipt = json.loads(path.read_text())
        if (
            receipt["model_sha256"] != weight_hash
            or receipt["input_sha256"] != item["source_sha256"]
        ):
            raise ValueError("Unexpected cached MuScriptor model or input")
        pred = receipt["notes"]
    else:
        from muscriptor import NoteEndEvent

        pred = []
        for event in model.transcribe(item["source"], instruments=FAMILIES[item["part"]]):
            if isinstance(event, NoteEndEvent):
                start = event.start_event.start_time
                end = min(event.end_time, item["duration"])
                if 0 <= start < end:
                    pred.append(
                        {
                            "start": start,
                            "end": end,
                            "pitch": event.start_event.pitch,
                            "instrument": event.start_event.instrument,
                        }
                    )
        path.write_text(
            json.dumps(
                {
                    "model_sha256": weight_hash,
                    "input_sha256": item["source_sha256"],
                    "notes": pred,
                },
                indent=2,
            )
        )
    row = {
        "id": item["id"],
        "part": item["part"],
        "dataset": item["dataset"],
        "split": "test",
        "setting": "default",
        **score(item["reference"], pred),
    }
    (folder / "scores.json").write_text(json.dumps([row], indent=2))
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--limit-per-condition", type=int)
    parser.add_argument("--parts", nargs="+", choices=sorted(FAMILIES), default=list(FAMILIES))
    parser.add_argument(
        "--minutes", type=float, help="Yield at an item boundary before lock expiry"
    )
    args = parser.parse_args()
    if args.minutes is not None and not 0 < args.minutes <= 50:
        parser.error("--minutes must be positive and no greater than 50")
    deadline = time.monotonic() + 60 * args.minutes if args.minutes is not None else None
    root = args.root
    # Fixed inference settings: no tuning. Interleave conditions, so completed
    # items are not monopolized by the first instrument.
    groups = []
    for dataset, part in (
        ("guitarset", "guitar"),
        ("slakh-keys", "keyboard"),
        ("slakh-synth", "keyboard"),
        ("slakh", "guitar"),
        ("slakh", "bass"),
    ):
        if part not in args.parts:
            continue
        manifest = json.loads((root / f"{dataset}-manifest.json").read_text())
        group = [i for i in manifest if i["part"] == part and i["split"] == "test"]
        random.Random(f"20261203/{dataset}/{part}").shuffle(group)
        if args.limit_per_condition:
            group = group[: args.limit_per_condition]
        groups.append(group)
    weight_hash = digest(args.weights)
    from muscriptor import TranscriptionModel

    model = TranscriptionModel.load_model(args.weights, device="mps")
    results: dict[str, list[dict[str, Any]]] = {}
    for group in groups:
        for item in group:
            folder = root / "runs" / item["dataset"] / "muscriptor" / item["id"]
            if (folder / "scores.json").exists():
                key = f"{item['dataset']}/{item['part']}"
                results.setdefault(key, []).extend(json.loads((folder / "scores.json").read_text()))
    # Recompute each group summary from its complete receipts, rather than the
    # prefix of an interrupted sweep. Keep other conditions in the summary.
    summary_path = root / "muscriptor-summary.json"
    previous = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for items in itertools.zip_longest(*groups):
        for item in items:
            if item is None:
                continue
            if deadline is not None and time.monotonic() >= deadline:
                print("Lock window ended at an item boundary; receipts preserved.", flush=True)
                return
            folder = root / "runs" / item["dataset"] / "muscriptor" / item["id"]
            row = evaluate_item(item, model, weight_hash, folder)
            key = f"{item['dataset']}/{item['part']}"
            rows = results.setdefault(key, [])
            rows[:] = [r for r in rows if r["id"] != row["id"]]
            rows.append(row)
            summary_path.write_text(
                json.dumps({**previous, **{k: summary(v) for k, v in results.items()}}, indent=2)
            )
            print(f"muscriptor {item['id']} test finished", flush=True)


if __name__ == "__main__":
    main()
