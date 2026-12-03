"""Score the current production Basic Pitch path without overwriting threshold-sweep receipts."""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any

from acoustic.media import decode
from acoustic.note_model import MODEL, BasicPitch
from acoustic.transcription_instruments import sw_guitar_stems
from audio_transcription import inspect_stems

from .evaluate import summary
from .metrics import score
from .prepare import digest
from .separated import COHORTS, category, separated_item


def family(item: dict[str, Any]) -> str:
    kind = category(item)
    if kind.startswith("synth-"):
        return "synth"
    return "keys" if item["part"] == "keyboard" else kind


def frozen_items(root: Path) -> list[tuple[dict[str, Any], bool]]:
    items = [
        (item, False)
        for dataset in ("guitarset", *COHORTS)
        for item in json.loads((root / f"{dataset}-manifest.json").read_text())
        if item["split"] == "test"
    ]
    for row in json.loads((root / "separated-plan.json").read_text()):
        item = separated_item(row)
        mix = Path(row["mix"])
        manifest = inspect_stems(
            mix.parent / "bundle/manifest.json", mix.parent / "recording/manifest.json"
        )
        target = row["target"]
        if (
            digest(mix) != row["mix_sha256"]
            or manifest["recording_id"] != row["mix_sha256"]
            or manifest["stems"][target]["sha256"] != item["source_sha256"]
        ):
            raise ValueError(f"Separated bundle identity mismatch: {item['id']}")
        guitar_from_mix = target in sw_guitar_stems(manifest)
        items.append((item, guitar_from_mix))
    return items


def run(root: Path, output: Path) -> None:
    items = frozen_items(root)
    output.mkdir(parents=True, exist_ok=False)
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True
    ).strip()
    model = BasicPitch()
    (output / "identity.json").write_text(
        json.dumps({"revision": revision, "model_sha256": digest(MODEL)}, indent=2) + "\n"
    )
    rows = []
    for item, guitar_from_mix in items:
        source = Path(item["source"])
        if (
            digest(source) != item["source_sha256"]
            or digest(Path(item["label"])) != item["label_sha256"]
        ):
            raise ValueError(f"Frozen item identity mismatch: {item['id']}")
        notes = [
            {**asdict(n), "end": min(n.end, item["duration"])}
            for n in model.predict(
                decode(source), family=family(item), guitar_from_mix=guitar_from_mix
            )
            if 0 <= n.start < min(n.end, item["duration"])
        ]
        group = (
            f"guitarset-{item['id'].split('_')[-1]}"
            if item["dataset"] == "guitarset"
            else f"{item['dataset']}/{category(item)}"
        )
        row = {
            "id": item["id"],
            "dataset": item["dataset"],
            "group": group,
            "family": family(item),
            "source_sha256": item["source_sha256"],
            "label_sha256": item["label_sha256"],
            "guitar_from_mix": guitar_from_mix,
            **score(item["reference"], notes),
        }
        directory = output / item["dataset"] / item["id"]
        directory.mkdir(parents=True)
        (directory / "notes.json").write_text(json.dumps(notes) + "\n")
        (directory / "scores.json").write_text(json.dumps(row, indent=2) + "\n")
        rows.append(row)
        print(item["dataset"], item["id"], flush=True)
    (output / "per-item.json").write_text(json.dumps(rows, indent=2) + "\n")
    groups = sorted({row["group"] for row in rows})
    (output / "summary.json").write_text(
        json.dumps(
            {group: summary([row for row in rows if row["group"] == group]) for group in groups},
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.root, args.output)
