"""Tune residual-note bleed suppression using only validation stems."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from acoustic.media import decode
from acoustic.nonband import pitch_support as signal_support
from research.nonband_audio.evaluate import (
    as_records,
    counts,
    decode_cached,
    f1,
    pooled,
)
from research.transcription_gt.basic import Settings

SETTINGS = (Settings(), Settings(0.15, 0.7, 15), Settings(0.2, 0.7, 15), Settings(0.2, 0.7, 10))
RATIOS = (0.0, 0.125, 0.25, 0.5, 1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [
        r for r in json.loads(args.manifest.read_text())["tracks"] if r["split"] == "validation"
    ]
    result: list[dict[str, Any]] = []
    for settings in SETTINGS:
        by_ratio: dict[float, list[tuple[int, int, int]]] = {ratio: [] for ratio in RATIOS}
        for row in rows:
            waves = [
                decode(Path(row["separation"][name]))
                for name in ("sw-other", "sw-guitar", "sw-piano")
            ]
            spans = decode_cached(args.output / "cache" / row["track"] / "sw-other.npz", settings)
            ratios = [
                signal_support(waves[0], span)
                / max(1e-9, *(signal_support(x, span) for x in waves[1:]))
                for span in spans
            ]
            for ratio in RATIOS:
                kept = [span for span, strength in zip(spans, ratios) if strength >= ratio]
                by_ratio[ratio].append(
                    counts(pooled(row["reference"], "nonband"), as_records(kept, "other"))
                )
        for ratio, values in by_ratio.items():
            macro = float(np.mean([f1(v) for v in values]))
            micro = f1(
                (sum(v[0] for v in values), sum(v[1] for v in values), sum(v[2] for v in values))
            )
            result.append(
                {
                    "settings": asdict(settings),
                    "ratio": ratio,
                    "rows": values,
                    "macro_f1": macro,
                    "micro_f1": micro,
                }
            )
    (args.output / "bleed-tune.json").write_text(json.dumps(result, indent=2))
    for item in sorted(result, key=lambda x: -x["micro_f1"]):
        print(item["settings"], item["ratio"], item["micro_f1"], item["macro_f1"])


if __name__ == "__main__":
    main()
