"""Summarize family-specific output diagnostics without oracle attribution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from research.nonband_audio.evaluate import as_records, counts, decode_cached, f1, pooled
from research.transcription_gt.basic import Settings

Record = dict[str, Any]


def summarize(rows: list[Record], root: Path) -> Record:
    families = ("strings", "brass", "woodwind", "organ", "pad", "choir")
    result: Record = {}
    stems = list(rows[0]["separation"])
    for family in families:
        result[family] = {}
        for stem in stems:
            matches = []
            gains = []
            for row in rows:
                spans = decode_cached(root / "cache" / row["track"] / f"{stem}.npz", Settings())
                ref = pooled(row["reference"], family)
                matches.append(counts(ref, as_records(spans, family)))
                raw = json.loads((root / "wet-projections" / f"{row['track']}.json").read_text())
                if family in raw[stem]["source_gain"]:
                    gains.append(abs(raw[stem]["source_gain"][family]))
            r, e, m = (sum(v[i] for v in matches) for i in range(3))
            result[family][stem] = {
                "counts": [r, e, m],
                "precision": m / e if e else 0.0,
                "recall": m / r if r else 0.0,
                "micro_f1": f1((r, e, m)),
                "macro_f1": float(np.mean([f1(v) for v in matches])),
                "median_absolute_wet_projection_gain": float(np.median(gains)) if gains else None,
                "active_source_tracks": len(gains),
            }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    args = parser.parse_args()
    rows = [r for r in json.loads(args.manifest.read_text())["tracks"] if r["split"] == args.split]
    result = summarize(rows, args.output)
    (args.output / f"stages-{args.split}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
