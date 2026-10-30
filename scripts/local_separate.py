from __future__ import annotations

import argparse
import importlib.metadata
import json
import time
from pathlib import Path

from separation_model_worker import load_model, separate
from separation_orchestrator import export_local

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["guitar-bsroformer"])
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--targets", required=True, nargs="+")
    args = parser.parse_args()
    registry = json.loads((ROOT / "config/separation-models.json").read_text())
    model = next(
        item
        for item in registry["models"]
        if item["id"] == "bs-roformer-sw-fixed-installed"
    )
    if not set(args.targets) <= set(model["targets"]):
        raise ValueError("Unsupported target; use the instrument-map separation plan")
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "manifest.json"
    record = {"status": "running", "model": args.model, "stems": []}
    target.write_text(json.dumps(record, indent=2))
    started = time.monotonic()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    job = {
        "song": "local",
        "model": model,
        "input": str(args.input),
        "output": str(args.output),
        "targets": args.targets,
        "selected_outputs": args.targets,
    }
    network, extra = load_model(model)
    separate(job, network, extra)
    outputs = export_local({"work_dir": str(args.output)}, job, model)
    record["stems"] = [
        {
            "name": item["stem"],
            "flac": item["flac"],
            "mp3": item["mp3"],
            "duration_seconds": item["frames"] / item["sample_rate"],
        }
        for item in outputs
    ]
    record.update(
        status="completed",
        elapsed_seconds=time.monotonic() - started,
        listening_verified=False,
        torch_version=importlib.metadata.version("torch"),
    )
    target.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
