"""Re-evaluate Basic Pitch synth admission and release on the fixed new-performance panel."""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from acoustic.features import RATE
from acoustic.file_identity import file_sha256
from acoustic.media import decode
from acoustic.note_model import BasicPitch, NoteSpan
from acoustic.note_release import refine_synth_releases

from .metrics import score

SETTINGS = {"pre40": (0.29, 0.52, 7), "pr40": (0.20, 0.70, 10)}


def record(item: dict[str, Any], notes: list[NoteSpan]) -> dict[str, Any]:
    spans = [
        {**asdict(note), "end": min(note.end, item["duration"])}
        for note in notes
        if 0 <= note.start < min(note.end, item["duration"])
    ]
    return {"notes": spans, "metrics": score(item["reference"], spans)}


def evaluate(manifest: Path) -> dict[str, Any]:
    items = [item for item in json.loads(manifest.read_text()) if item["family"] == "synth"]
    if not items or any(item["split"] != "test" for item in items):
        raise ValueError("Expected a frozen synth test panel")
    model = BasicPitch()
    rows: list[dict[str, Any]] = []
    for item in items:
        path = Path(item["source"])
        if file_sha256(path) != item["source_sha256"]:
            raise ValueError(f"Source changed: {path}")
        x = decode(path)
        activity, attacks, step = model._activations(x)

        results = {}
        for name, settings in SETTINGS.items():
            spans = model._decode(activity, attacks, len(x), step, *settings)
            results[name + "_raw"] = record(item, spans)
            results[name + "_release"] = record(
                item,
                refine_synth_releases(x, spans, activity, attacks, step / RATE) if spans else spans,
            )
        results["product_default"] = record(item, model.predict(x, family="synth"))
        for mode in ("ranker", "combined"):
            model.synth_pitch_ranker = mode == "ranker"
            model.synth_pitch_combined = mode == "combined"
            results[mode] = record(item, model.predict(x, family="synth"))
        model.synth_pitch_ranker = model.synth_pitch_combined = False
        rows.append({"id": item["id"], "results": results, "source_sha256": item["source_sha256"]})
    summary: dict[str, dict[str, dict[str, float]]] = {}
    for name in rows[0]["results"]:
        summary[name] = {}
        for metric in ("onset", "offset"):
            values = [row["results"][name]["metrics"][metric]["f1"] for row in rows]
            summary[name][metric] = {"mean": mean(values), "sd": stdev(values)}
    return {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "manifest_sha256": file_sha256(manifest),
        "model_sha256": file_sha256(model.path),
        "settings": SETTINGS,
        "summary": summary,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output file")
    result = evaluate(args.manifest)
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
