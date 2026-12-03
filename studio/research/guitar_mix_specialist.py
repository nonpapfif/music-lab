"""Compare the existing tuned Tsumugi worker on developmental mixtures only."""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from acoustic.note_model import NoteSpan
from research.guitar_mix_data import read_json, write_json
from research.guitar_mix_notes import competitors, load_items, matching
from research.transcription_gt.metrics import score
from research.transcription_gt.tsumugi import Runner
from stem_separation.runtime import assets_root


def combine(
    basic: list[dict[str, Any]], specialist: list[dict[str, Any]], policy: str
) -> list[dict[str, Any]]:
    pairs = matching(basic, specialist)
    if policy == "intersection":
        return [basic[i] for i, _ in pairs]
    if policy == "union":
        matched = {j for _, j in pairs}
        return sorted(
            basic + [note for j, note in enumerate(specialist) if j not in matched],
            key=lambda note: note["start"],
        )
    raise ValueError("Unknown ensemble policy")


def run(folder: Path, cohort: str, cpu: bool, bias: float) -> None:
    import torch

    if cpu:
        torch.backends.mps.is_available = lambda: False
        torch.cuda.is_available = lambda: False
    runner = Runner()
    results = []
    suffix = "" if bias == 0.5 else f"-bias{bias:g}"
    for row in load_items(folder, "tune"):
        if row["cohort"] != cohort:
            continue
        source = competitors(row, folder)["guitar"]
        target = folder / ("specialist" + suffix) / (row["id"] + ".json")
        started = time.monotonic()
        target.parent.mkdir(parents=True, exist_ok=True)
        specialist = runner.run(source, "guitar", target, bias)
        receipt = read_json(folder / "features" / (row["id"] + ".json"))
        basic = [asdict(NoteSpan(**note)) for note in receipt["baseline"]]
        result = {
            "id": row["id"],
            "elapsed_seconds": time.monotonic() - started,
            "basic": score(row["reference"], basic),
            "tsumugi": score(row["reference"], specialist),
            "intersection": score(row["reference"], combine(basic, specialist, "intersection")),
            "union": score(row["reference"], combine(basic, specialist, "union")),
        }
        results.append(result)
        print(row["id"], result["elapsed_seconds"], flush=True)
    write_json(folder / f"specialist-{cohort}{suffix}.json", results)


def tabcnn(folder: Path, cohort: str) -> None:
    """Independent-checkpoint diagnostic, using the already shipped note states."""
    from musiccopy.transcription.transcribe_tabcnn import transcribe

    weights = assets_root() / "models/transcription/tabcnn-gpfx/tabcnn-gpfx.onnx"
    results = []
    for row in load_items(folder, "tune"):
        if row["cohort"] != cohort:
            continue
        source = competitors(row, folder)["guitar"]
        output = folder / "tabcnn" / row["id"]
        path = output / "notes.json"
        if path.exists():
            record = read_json(path)
        else:
            record = transcribe(source, weights, output, 0.0, row["duration"])
        notes = [
            {
                "start": n["start_seconds"],
                "end": n["end_seconds"],
                "pitch": n["pitch"],
                "score": n["mean_class_probability"],
            }
            for n in record["notes"]
        ]
        basic = read_json(folder / "features" / (row["id"] + ".json"))["baseline"]
        results.append(
            {
                "id": row["id"],
                "basic": score(row["reference"], basic),
                "tabcnn": score(row["reference"], notes),
                "intersection": score(row["reference"], combine(basic, notes, "intersection")),
                "union": score(row["reference"], combine(basic, notes, "union")),
            }
        )
        print(row["id"], flush=True)
    write_json(folder / f"tabcnn-{cohort}.json", results)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cohort", choices=("slakh", "egset12", "guitarset"), required=True)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--bias", type=float, default=0.5)
    parser.add_argument("--tabcnn", action="store_true")
    args = parser.parse_args()
    if args.tabcnn:
        tabcnn(args.folder, args.cohort)
    else:
        run(args.folder, args.cohort, args.cpu, args.bias)


if __name__ == "__main__":
    main()
