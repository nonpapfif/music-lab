"""Evaluate key evidence from an installed Demucs model without changing the mix or stems."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import resample_poly

from acoustic.key_estimation import KeyEvidence, collect_evidence, key_frames
from acoustic.media import decode
from research.key_accuracy import evidence_record, gt_items, measure, predict, write

Record = dict[str, Any]
GENRES = ("country", "disco", "metal", "pop", "rock")


def sample(root: Path, stage: str) -> list[Record]:
    items = gt_items(root, stage)
    return [
        row
        for genre in GENRES
        for row in sorted(
            [r for r in items if r["id"].startswith(genre + ".")],
            key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest(),
        )[:2]
    ]


def extract(root: Path, stage: str, model_root: Path, device: str) -> None:
    torch = importlib.import_module("torch")
    torch.set_num_threads(2)
    model = importlib.import_module("demucs.pretrained").get_model("955717e8", repo=model_root)
    apply = importlib.import_module("demucs.apply").apply_model
    for i, item in enumerate(sample(root / "datasets", stage)):
        path = root / "key-only/stems" / stage / (item["id"] + ".json")
        if path.is_file():
            continue
        print(f"{stage} stem {i + 1}/10 {item['id']}", flush=True)
        x = decode(Path(item["audio"]))
        up = resample_poly(x, 2, 1).astype(np.float32)
        center, scale = float(up.mean()), float(up.std())
        wave = torch.from_numpy(np.stack([(up - center) / scale] * 2))[None]
        result = apply(model, wave, device=device, shifts=0, split=True, progress=False)
        values = result[0].detach().cpu().numpy().mean(axis=1) * scale + center
        stems = {
            name: resample_poly(values[j].astype(np.float64), 1, 2)[: len(x)]
            for j, name in enumerate(model.sources)
        }
        mix = collect_evidence(key_frames(x))
        harmonic = collect_evidence(key_frames(stems["bass"] + stems["other"] + stems["vocals"]))
        accompaniment = collect_evidence(key_frames(stems["bass"] + stems["other"]))
        bass = collect_evidence(key_frames(stems["bass"]))
        variants = {
            "mix": mix,
            "harmonic": harmonic,
            "accompaniment": accompaniment,
            "separate_bass": KeyEvidence(
                harmonic.chroma,
                bass.chroma,
                accompaniment.chords,
                mix.notes,
                harmonic.strength,
                harmonic.duration,
            ),
        }
        write(
            path,
            {"item": item, "methods": {name: evidence_record(e) for name, e in variants.items()}},
        )


def evaluate(root: Path, stage: str) -> None:
    keys = root / "key-only"
    config = json.loads((keys / "locked.json").read_text())["chord"]
    data = keys / "stems" / stage
    rows = [json.loads(p.read_text()) for p in sorted(data.glob("*.json"))]
    if len(rows) != 10:
        raise ValueError(f"Expected all ten stem inputs, got {len(rows)}")
    methods = rows[0]["methods"]
    predictions = {
        name: [predict({"evidence": r["methods"][name], "local": []}, config)[0] for r in rows]
        for name in methods
    }
    summary = {name: measure(rows, values) for name, values in predictions.items()}
    output = {"config": config, "metrics": summary, "items": rows, "predictions": predictions}
    if stage == "tune":
        output["winner"] = max(summary, key=lambda m: summary[m]["macro_weighted"])
        write(keys / "stems/locked.json", output["winner"])
    else:
        output["tune_winner"] = json.loads((keys / "stems/locked.json").read_text())
    write(keys / "stems" / f"{stage}-summary.json", output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("tune", "test"))
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    if args.stage == "test" and not (args.root / "key-only/stems/locked.json").is_file():
        raise ValueError("Freeze stem evidence selection on tuning data first")
    if not args.evaluate_only:
        extract(args.root, args.stage, args.models, args.device)
    evaluate(args.root, args.stage)


if __name__ == "__main__":
    main()
