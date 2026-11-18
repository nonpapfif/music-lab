from __future__ import annotations

import argparse
import fcntl
import importlib.metadata
import json
import subprocess
import time
from pathlib import Path

from musiccopy.separation.registry import DEFAULT_REGISTRY, read_models
from musiccopy.separation.separation_model_worker import (
    file_sha256,
    load_model,
    model_sha256,
    separate,
)
from musiccopy.separation.separation_orchestrator import (
    STEM_ALIASES,
    MP3RecoveryError,
    export_local,
    link_file,
    restore_output,
    save,
)


def run(args: argparse.Namespace, model: dict) -> None:
    if not set(args.targets) <= set(model["targets"]):
        raise ValueError("Unsupported target; use the instrument-map separation plan")
    source = args.input.resolve(strict=True)
    output = args.output.resolve()
    target = output / "manifest.json"
    identity = {
        "input_sha256": file_sha256(source),
        "model_sha256": model_sha256(model),
        "targets": sorted(set(args.targets)),
    }
    record = {"status": "running", "model": args.model, **identity, "stems": []}
    available = {}
    if target.is_file():
        previous = json.loads(target.read_text())
        if any(previous.get(key) != value for key, value in identity.items()):
            raise RuntimeError("Saved local identity differs; use a separate output directory")
        for item in previous["stems"]:
            try:
                item = restore_output(item, source)
            except MP3RecoveryError:
                raise
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
                continue
            available[item["name"]] = item
            destination = output / "by-part" / "local" / item["name"]
            for key in ("flac", "mp3"):
                link_file(Path(item[key]), destination / (model["id"] + "." + key))
        record = {**previous, "status": "running", "stems": list(available.values())}
        record.pop("error", None)
    elif any(output.glob("*.flac")) or any(output.glob("*.wav")) or any(output.glob("*.mp3")):
        raise RuntimeError("Existing audio lacks a saved identity; use a separate output directory")

    remaining = [stem for stem in args.targets if STEM_ALIASES.get(stem, stem) not in available]
    if remaining:
        import torch

        save(target, record)
        started = time.monotonic()
        torch.set_num_threads(4)
        torch.manual_seed(0)
        job = {
            **identity,
            "song": "local",
            "model": model,
            "input": str(source),
            "output": str(output),
            "targets": remaining,
            "selected_outputs": remaining,
        }

        def persist(outputs: list[dict]) -> None:
            for item in outputs:
                available[item["stem"]] = {
                    "name": item["stem"],
                    "flac": item["flac"],
                    "mp3": item["mp3"],
                    "flac_sha256": item["flac_sha256"],
                    "mp3_sha256": item["mp3_sha256"],
                    "duration_seconds": item["frames"] / item["sample_rate"],
                }
            record["stems"] = list(available.values())
            save(target, record)

        try:
            network, extra = load_model(model)
            separate(job, network, extra)
            export_local({"work_dir": str(output)}, job, model, persist)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            record.update(status="partial", error=str(error))
            save(target, record)
            raise
        record.update(
            elapsed_seconds=time.monotonic() - started,
            listening_verified=False,
            torch_version=importlib.metadata.version("torch"),
        )
    record["status"] = "completed"
    save(target, record)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["guitar-bsroformer"])
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--targets", required=True, nargs="+")
    args = parser.parse_args()
    registry = read_models(DEFAULT_REGISTRY)
    model = next(item for item in registry if item["id"] == "bs-roformer-sw-fixed-installed")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "local-separation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, model)


if __name__ == "__main__":
    main()
