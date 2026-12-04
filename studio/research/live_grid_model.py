"""Batch the pinned CPU Beat This checkpoint for the live-grid experiment."""

import argparse
import json
from pathlib import Path

from acoustic.live_beat_worker import load_estimator, predict
from research.live_grid_eval import digest, save


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--renders", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    estimator = load_estimator(args.checkpoint)
    rows = []
    for row in json.loads(args.renders.read_text()):
        source = Path(row["path"])
        if digest(source) != row["sha256"]:
            raise ValueError("Prepared render changed")
        raw = predict(estimator, source)
        rows.append(row | raw)
        print(row["id"], row["condition"], len(raw["raw_beats"]), flush=True)
    save(args.output, rows)


if __name__ == "__main__":
    main()
