"""Tune dedicated family routes and note-level cross-stem attribution on validation only."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from acoustic.media import decode
from acoustic.nonband import pitch_support
from acoustic.note_model import BasicPitch, NoteSpan
from research.nonband_audio.evaluate import as_records, cache, counts, decode_cached, f1, pooled
from research.transcription_gt.basic import Settings

Record = dict[str, Any]
ROUTES = {
    "strings": ("mega-strings", "mega-bowed_strings"),
    "brass": ("mega-brass",),
    "woodwind": ("mega-woodwind", "mega-wind"),
    "choir": ("mega-back-vocal",),
    "organ": ("mega-organ",),
    # A generic synth output does not establish a pad identity.
}
CONFIGS = (
    Settings(),
    Settings(0.15, 0.70, 15),
    Settings(0.20, 0.70, 10),
    Settings(0.29, 0.70, 7),
    Settings(0.38, 0.70, 7),
    Settings(0.29, 0.52, 4),
    Settings(0.20, 0.52, 7),
)
CORE_RATIOS = (0.0, 0.125, 0.25, 0.5, 1.0)


def route_tune(rows: list[Record], root: Path) -> Record:
    if any(r["split"] != "validation" for r in rows):
        raise ValueError("Route selection accepts validation only")
    result: list[Record] = []
    for family, names in ROUTES.items():
        for name in names:
            for settings in CONFIGS:
                counts_by_ratio: dict[float, list[tuple[int, int, int]]] = defaultdict(list)
                for row in rows:
                    folder = root / "cache" / row["track"]
                    spans = decode_cached(folder / f"{name}.npz", settings)
                    paths = row["separation"]
                    x = decode(Path(paths[name]))
                    core = [decode(Path(paths[k])) for k in ("sw-guitar", "sw-piano")]
                    ratios = [
                        pitch_support(x, n) / max(1e-9, *(pitch_support(y, n) for y in core))
                        for n in spans
                    ]
                    for ratio in CORE_RATIOS:
                        keep = [n for n, support in zip(spans, ratios) if support >= ratio]
                        counts_by_ratio[ratio].append(
                            counts(pooled(row["reference"], family), as_records(keep, family))
                        )
                for ratio, values in counts_by_ratio.items():
                    r, e, m = (sum(v[i] for v in values) for i in range(3))
                    result.append(
                        {
                            "family": family,
                            "stem": name,
                            "settings": asdict(settings),
                            "core_ratio": ratio,
                            "rows": values,
                            "counts": [r, e, m],
                            "micro_f1": f1((r, e, m)),
                            "macro_f1": float(np.mean([f1(v) for v in values])),
                        }
                    )
    winners = {}
    for family in ROUTES:
        candidates = [r for r in result if r["family"] == family]
        selected = max(candidates, key=lambda r: r["micro_f1"])
        if selected["counts"][0] > 0:
            winners[family] = selected
    return {"grid": result, "selected": winners}


def classify(spans: list[NoteSpan], row: Record, selected: Record) -> list[Record]:
    residual = decode(Path(row["separation"]["sw-other"]))
    sources = {
        family: decode(Path(row["separation"][route["stem"]])) for family, route in selected.items()
    }
    result = []
    for note in spans:
        support = pitch_support(residual, note)
        candidates = sorted(
            [
                (family, pitch_support(x, note) / max(support, 1e-9))
                for family, x in sources.items()
            ],
            key=lambda item: -item[1],
        )
        if not candidates:
            continue
        first = candidates[0]
        second = candidates[1][1] if len(candidates) > 1 else 0.0
        result.append(
            {
                **asdict(note),
                "family": first[0],
                "relative_amplitude": first[1],
                "margin": first[1] / max(1e-9, second),
            }
        )
    return result


def attribution_scores(
    rows: list[Record], predictions: dict[str, list[Record]], amplitude: float, margin: float
) -> Record:
    aggregate = np.zeros(3, dtype=int)
    classified = np.zeros(3, dtype=int)
    for row in rows:
        notes = predictions[row["track"]]
        ref = pooled(row["reference"], "nonband")
        estimates = [
            n
            if n["relative_amplitude"] >= amplitude and n["margin"] >= margin
            else {**n, "family": "other"}
            for n in notes
        ]
        aggregate += counts(ref, estimates, by_family=True)
        classified += counts(ref, [n for n in estimates if n["family"] != "other"], by_family=True)
    return {
        "amplitude": amplitude,
        "margin": margin,
        "all_counts": aggregate.tolist(),
        "classified_counts": classified.tolist(),
        "f1": f1(tuple(aggregate.tolist())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", required=True, choices=("validation", "test"))
    args = parser.parse_args()
    rows = [r for r in json.loads(args.manifest.read_text())["tracks"] if r["split"] == args.split]
    model = BasicPitch()
    for row in rows:
        cache(row, args.output / "cache" / row["track"], model)
    selection = args.output / "family-route-selected.json"
    if args.split == "validation":
        result = route_tune(rows, args.output)
        (args.output / "family-route-grid.json").write_text(json.dumps(result, indent=2))
        selected = result["selected"]
        (selection).write_text(json.dumps(selected, indent=2))
    else:
        selected = json.loads(selection.read_text())

    predictions = {}
    for row in rows:
        path = args.output / "candidate" / row["track"] / "source.json"
        source = json.loads(path.read_text())
        spans = [
            NoteSpan(**n)
            for t in source["tracks"]
            if t["name"] == "other"
            for n in t["model_notes"]
        ]
        predictions[row["track"]] = classify(spans, row, selected)
    (args.output / f"family-attribution-{args.split}.json").write_text(
        json.dumps(predictions, indent=2)
    )
    attr_selection = args.output / "family-attribution-selected.json"
    if args.split == "validation":
        scores = [
            attribution_scores(rows, predictions, amplitude, margin)
            for amplitude in (0.25, 0.5, 0.75, 1.0, 1.5)
            for margin in (1.0, 1.25, 1.5, 2.0)
        ]
        (args.output / "family-attribution-grid.json").write_text(json.dumps(scores, indent=2))
        best = max(scores, key=lambda s: s["f1"])
        attr_selection.write_text(json.dumps(best, indent=2))
    else:
        choice = json.loads(attr_selection.read_text())
        score = attribution_scores(rows, predictions, choice["amplitude"], choice["margin"])
        (args.output / "family-attribution-test.json").write_text(json.dumps(score, indent=2))
        print(score)


if __name__ == "__main__":
    main()
