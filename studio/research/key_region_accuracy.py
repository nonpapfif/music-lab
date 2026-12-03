"""Compare regional key candidates on constant-key and independently annotated modulation audio."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np

from acoustic.analyzer import AudioAnalyzer
from acoustic.features import Audio, _key
from acoustic.key_estimation import collect_evidence, key_frames
from acoustic.media import decode
from research.key_accuracy import baseline_notes, evidence_record, gt_items, predict, score, write

Record = dict[str, Any]
MARGINS = (0.0, 0.05, 0.15, 0.3)
GENRES = (
    "blues",
    "classical",
    "country",
    "disco",
    "hiphop",
    "jazz",
    "metal",
    "pop",
    "reggae",
    "rock",
)


def selection(data: Path, stage: str) -> list[Record]:
    items = gt_items(data, stage)
    constant = [
        item
        for genre in GENRES
        for item in sorted(
            [r for r in items if r["id"].startswith(genre + ".")],
            key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest(),
        )[:2]
    ]
    if stage == "test":
        modulation = json.loads((data / "giantsteps/modulation-sample.json").read_text())
        constant += modulation
    return constant


def windows(source: Record) -> list[Record]:
    bars = {b["bar"]: b for b in source["timeline"]}
    output = []
    for section in source["sections"]:
        for first in range(section["start_bar"], section["end_bar"] + 1, 8):
            last = min(first + 7, section["end_bar"])
            if last - first < 3:
                continue
            output.append(
                {
                    "start_bar": first,
                    "end_bar": last,
                    "start": bars[first]["start"],
                    "end": bars[last]["end"],
                }
            )
    return output


def labeled_regions(source: Record, x: Audio) -> list[Record]:
    bars = {b["bar"]: b for b in source["timeline"]}
    if not source["local_key_candidates"]:
        # The historical mix-only analyzer used a note histogram, not the branch
        # spectral estimate. Recompute this fallback regardless of source cache age.
        historical_key = _key(baseline_notes(x, "mix", None))
        return [{"start": 0.0, "end": source["duration_seconds"], "key": historical_key}]
    return [
        {"start": bars[k["start_bar"]]["start"], "end": bars[k["end_bar"]]["end"], "key": k["name"]}
        for k in source["local_key_candidates"]
    ]


def duration_scores(ref: list[Record], predicted: list[Record]) -> Record:
    changes = sorted({float(r[k]) for r in ref + predicted for k in ("start", "end")})
    totals: dict[str, float] = {"weighted": 0.0, "exact": 0.0, "coverage": 0.0}
    duration = 0.0
    for a, b in itertools.pairwise(changes):
        at = (a + b) / 2
        truth = next((r["key"] for r in ref if r["start"] <= at < r["end"]), None)
        if truth is None:
            continue
        guess = next((r["key"] for r in predicted if r["start"] <= at < r["end"]), None)
        value = score(truth, guess)
        duration += b - a
        totals["weighted"] += value["weighted"] * (b - a)
        totals["exact"] += (value["error"] == "exact") * (b - a)
        totals["coverage"] += bool(guess) * (b - a)
    return {k: v / duration for k, v in totals.items()}


def evaluate(item: Record, root: Path, config: Record, margins: list[float]) -> Record:
    path = Path(item["audio"])
    source_path = root / "source" / item["id"] / "source.json"
    if source_path.is_file():
        source = json.loads(source_path.read_text())
    else:
        source = AudioAnalyzer().analyze(path, source_path.parent, backend="dsp")
    x = decode(path)
    frames = key_frames(x)
    ref = item.get("regions", [{"start": 0.0, "end": len(x) / 22050, "key": item.get("key")}])
    # Clip to the actual preserved file duration, never extrapolate beyond the audio.
    ref = [
        {**r, "end": min(r["end"], frames.duration)} for r in ref if r["start"] < frames.duration
    ]
    baseline = labeled_regions(source, x)
    global_key, _ = predict(
        {"evidence": evidence_record(collect_evidence(frames)), "local": []}, config
    )
    methods = {
        "studio": baseline,
        "global": [{"start": 0.0, "end": frames.duration, "key": global_key}],
    }
    candidates = [
        {**w, "evidence": evidence_record(collect_evidence(frames, start=w["start"], end=w["end"]))}
        for w in windows(source)
    ]
    for margin in margins:
        predicted = []
        for w in candidates:
            key, ranks = predict(
                {"evidence": w["evidence"], "local": []}, {**config, "margin": margin}
            )
            if key is not None:
                predicted.append({**w, "key": key, "ranks": ranks})
        methods[f"regions_{margin}"] = predicted or methods["global"]
    return {
        "item": item,
        "reference": ref,
        "methods": methods,
        "scores": {m: duration_scores(ref, p) for m, p in methods.items()},
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=("tune", "test"))
    args = p.parse_args()
    folder = args.root / "key-only"
    primary = json.loads((folder / "locked.json").read_text())["primary"]
    # Note transcriptions are not re-run separately for every local window.
    config = {**primary, "local": False}
    if config["kind"] == "profile":
        config["notes"] = 0.0
    root = folder / "region" / args.stage
    lock = folder / "region/locked.json"
    margins = list(MARGINS) if args.stage == "tune" else [json.loads(lock.read_text())]
    rows = []
    for i, item in enumerate(selection(args.root / "datasets", args.stage)):
        out = root / (item["id"] + ".json")
        if out.is_file():
            row = json.loads(out.read_text())
        else:
            print(f"{args.stage} region {i + 1} {item['id']}", flush=True)
            row = evaluate(item, root, config, margins)
            write(out, row)
        rows.append(row)
    summary = {
        domain: {
            m: {
                k: float(
                    np.mean([r["scores"][m][k] for r in rows if r["item"]["dataset"] == domain])
                )
                for k in ("weighted", "exact", "coverage")
            }
            for m in rows[0]["scores"]
        }
        for domain in sorted({r["item"]["dataset"] for r in rows})
    }
    write(folder / "region" / f"{args.stage}-summary.json", summary)
    if args.stage == "tune":
        best = max(margins, key=lambda m: summary["gtzan"][f"regions_{m}"]["weighted"])
        write(lock, best)


if __name__ == "__main__":
    main()
