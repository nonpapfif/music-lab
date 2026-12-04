"""Replay the rejected round-three detector on new DI only, without selecting a threshold."""

import argparse
import importlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

# Invoked as a file with the historical round-three checkout on PYTHONPATH.
from real_guitar_gt import pairs  # type: ignore[import-not-found]

from acoustic.note_model import NoteSpan

Record = dict[str, Any]


def replay(root: Path, model_path: Path) -> list[Record]:
    model_module = importlib.import_module("acoustic.guitar_event_model")
    contour_module = importlib.import_module("acoustic.guitar_contour")
    event_module = importlib.import_module("acoustic.guitar_events")
    scoring = importlib.import_module("research.guitar_event_score")
    media = importlib.import_module("acoustic.transcription_media")
    model = model_module.load_model(model_path)
    data = json.loads((root / "di-tab-v1.json").read_text())
    result = []
    for item in data["items"]:
        if item["condition"] != "DI":
            continue
        raw = json.loads((root / "master-runs" / item["id"] / "result.json").read_text())["raw"]
        spans = [NoteSpan(**n) for n in raw]
        x = media.decode(Path(item["source"]))
        events = event_module.events(contour_module.contour(x), spans)
        rows = {**item, "events": [asdict(e) for e in events]}
        output: Record = {"id": item["id"], "event_count": len(events), "classes": {}}
        for kind in model_module.CLASSES:
            predicted = scoring.predicted(rows, model, kind)
            truth = [n for n in item["reference"] if kind in n["kinds"]]
            grid = {}
            for threshold in scoring.THRESHOLDS:
                selected = [
                    (event, mark) for event, mark in predicted if mark["confidence"] >= threshold
                ]
                _, marks = scoring.merge_candidates(spans, selected, kind)
                valid = (
                    marks
                    if kind != "bend"
                    else [m for m in marks if m.get("amount") == 2 and m.get("release")]
                )
                grid[str(threshold)] = {
                    "reference": len(truth),
                    "predicted": len(marks),
                    "exact": len(pairs(truth, valid)),
                    "marks": marks,
                }
            output["classes"][kind] = grid
        result.append(output)
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    a = p.parse_args()
    (a.root / "motion-replay.json").write_text(json.dumps(replay(a.root, a.model), indent=2) + "\n")


if __name__ == "__main__":
    main()
