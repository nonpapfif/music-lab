"""Prospective human-only confirmation of a new policy after the first pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from acoustic.note_model import BasicPitch
from research.chord_accuracy import digest, write
from research.live_transcription import select, test_row
from research.live_transcription_data import guitar_record, render_item
from research.live_transcription_summary import note_results

CONDITIONS = ("clean", "crowd", "live", "room", "bleed")


def prepare(root: Path) -> None:
    confirmation = root / "confirmation"
    confirmation.mkdir(exist_ok=True)
    if not (confirmation / "selection.json").exists():
        tuning = json.loads((root / "tuning-rows-corrected.json").read_text())
        # The new policy does not use Slakh or progression 2/3 tuning rows.
        cohort = [
            row
            for row in tuning
            if row["dataset"] == "guitarset"
            and row["group"].endswith("1")
            and row["condition"] in ("clean", "crowd", "live")
        ]
        write(confirmation / "tuning-rows.json", cohort)
        write(confirmation / "selection.json", select(cohort))
    manifest = confirmation / "manifest.json"
    if not manifest.exists():
        source = json.loads((root.parent / "chords/guitarset-manifest.json").read_text())
        records = []
        used = {r["id"] for r in json.loads((root / "manifest.json").read_text())}
        for row in source:
            player, song, role = row["id"].split("_")
            group = song.split("-")[0]
            if int(player) >= 3 and group.endswith("2") and role == "comp":
                if row["id"] in used:
                    raise ValueError(f"Confirmation performance was already used: {row['id']}")
                records.append(guitar_record({**row, "split": "test", "group": group}))
        if len(records) != 30:
            raise ValueError("Expected all 30 independent confirmation performances")
        write(manifest, records)
    rows = []
    for item in json.loads(manifest.read_text()):
        rows.extend(render_item(root, item, CONDITIONS, output_root=confirmation))
    write(confirmation / "test-manifest.json", rows)
    write(
        confirmation / "frozen.json",
        {
            "selection_sha256": digest(confirmation / "selection.json"),
            "manifest_sha256": digest(manifest),
            "rendered_sha256": digest(confirmation / "test-manifest.json"),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("prepare", "test"))
    args = parser.parse_args()
    confirmation = args.root / "confirmation"
    if args.stage == "prepare":
        prepare(args.root)
    else:
        frozen = json.loads((confirmation / "frozen.json").read_text())
        for name, filename in (
            ("selection", "selection.json"),
            ("manifest", "manifest.json"),
            ("rendered", "test-manifest.json"),
        ):
            if digest(confirmation / filename) != frozen[name + "_sha256"]:
                raise ValueError(f"Confirmation freeze changed: {filename}")
        selection = json.loads((confirmation / "selection.json").read_text())
        rows = []
        model = BasicPitch()
        for row in json.loads((confirmation / "test-manifest.json").read_text()):
            rows.append(test_row(model, row, confirmation, selection))
            print(row["id"], flush=True)
        write(confirmation / "test-rows.json", rows)
        write(confirmation / "summary.json", note_results(rows))


if __name__ == "__main__":
    main()
