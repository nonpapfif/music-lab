from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Any

from .runtime import assets_root, file_sha256


def model_identity_sha256(model: dict[str, Any], assets: dict[str, str]) -> str:
    identity = {"settings": model, "assets": assets}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def model_asset_hashes(model: dict[str, Any]) -> dict[str, str]:
    paths = {asset["path"] for asset in model.get("assets", [])}
    paths.update(model[key] for key in ("config", "checkpoint") if model.get(key))
    return {path: file_sha256(Path(path)) for path in paths}


def model_functional_sha256(model: dict[str, Any], assets: dict[str, str], root: Path) -> str:
    """Bind relative registry settings and asset contents, independent of installation root."""
    portable = deepcopy(model)
    for key in ("model_dir", "config", "checkpoint"):
        if key in portable:
            portable[key] = Path(portable[key]).relative_to(root).as_posix()
    for asset in portable.get("assets", []):
        asset["path"] = Path(asset["path"]).relative_to(root).as_posix()
    relative_assets = {
        Path(path).relative_to(root).as_posix(): digest for path, digest in assets.items()
    }
    return model_identity_sha256(portable, relative_assets)


def model_sha256(model: dict[str, Any]) -> str:
    return model_identity_sha256(model, model_asset_hashes(model))


def load_model(model: dict[str, Any]) -> tuple[Any, Any]:
    import torch
    import yaml

    if model["runner"] != "msst":
        raise ValueError("Only the configured MVSep local models are supported")
    sys.path.insert(0, str(assets_root() / "vendor/msst"))
    from utils.model_utils import load_start_checkpoint
    from utils.settings import get_model_from_config, parse_args_inference

    config_data = yaml.full_load(Path(model["config"]).read_text())
    model_type = config_data.get("training", {}).get("model_type", model["model_type"])
    network, config = get_model_from_config(model_type, model["config"])
    args = parse_args_inference(
        {"model_type": model_type, "start_check_point": model["checkpoint"]}
    )
    checkpoint = torch.load(model["checkpoint"], map_location="cpu", weights_only=False)
    load_start_checkpoint(args, network, checkpoint, type_="inference")
    return network.eval(), (config, args)


def separate(job: dict[str, Any], network: Any, extra: Any) -> None:
    import torch
    from inference import run_folder

    model, output = job["model"], Path(job["output"])
    targets = job["targets"]
    if not targets or not set(targets) <= set(model["targets"]):
        raise ValueError("Explicit supported targets are required")
    source = Path(job["input"]).resolve(strict=True)
    if job.get("input_sha256") and file_sha256(source) != job["input_sha256"]:
        raise RuntimeError("The prepared input has changed")
    config, args = extra
    if job.get("strict_targets"):
        from utils.model_utils import prefer_target_instrument

        unsupported = set(targets) - set(prefer_target_instrument(config))
        if unsupported:
            raise ValueError(f"Model settings cannot emit: {', '.join(sorted(unsupported))}")
    args.filename_template = "{instr}"
    args.disable_detailed_pbar = True
    device = model.get("device", "cpu")
    network = network.to(device)
    with tempfile.TemporaryDirectory(prefix=".worker-", dir=output) as temporary:
        staging = Path(temporary)
        input_dir = staging / "input"
        input_dir.mkdir()
        (input_dir / source.name).symlink_to(source)
        args.input_folder = str(input_dir)
        args.store_dir = str(staging)
        with torch.inference_mode():
            run_folder(network, args, config, device, verbose=True, selected_instruments=targets)
        # Exports must only see raw files from this invocation.
        previous = list(output.glob("*.wav"))
        if previous:
            backup = Path(tempfile.mkdtemp(prefix="previous-raw-", dir=output))
            for path in previous:
                path.replace(backup / path.name)
        for path in staging.glob("*.wav"):
            path.replace(output / path.name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True, type=Path)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    job = json.loads(args.job.read_text())
    source_hash = file_sha256(Path(job["input"]))
    if job.get("input_sha256") and job["input_sha256"] != source_hash:
        raise RuntimeError("The prepared input has changed")
    output = Path(job["output"])
    import imageio_ffmpeg

    binary = Path(sys.executable).parent / "ffmpeg"
    if not binary.exists():
        directory_fd = os.open(binary.parent, os.O_RDONLY)
        try:
            fcntl.flock(directory_fd, fcntl.LOCK_EX)
            if not binary.exists():
                executable = shutil.which(imageio_ffmpeg.get_ffmpeg_exe())
                if executable is None:
                    raise RuntimeError("No usable ffmpeg executable was found")
                target = Path(executable).absolute()
                link = binary.parent.resolve() / binary.name
                if target == binary.absolute() or os.path.realpath(target) in {
                    str(link),
                    os.path.realpath(binary),
                }:
                    raise RuntimeError("No usable ffmpeg executable was found outside the link")
                if binary.is_symlink() and not binary.exists():
                    binary.unlink()
                if not binary.exists():
                    binary.symlink_to(target)
        finally:
            os.close(directory_fd)
    os.environ["PATH"] = str(binary.parent) + os.pathsep + os.environ.get("PATH", "")
    output.mkdir(parents=True, exist_ok=True)
    if importlib.util.find_spec("torch"):
        import torch

        torch.set_num_threads(4)
        torch.manual_seed(0)
    expected_model = job.get("model_sha256")
    if expected_model and model_sha256(job["model"]) != expected_model:
        raise RuntimeError("The local model or settings have changed")
    network, extra = load_model(job["model"])
    if not args.validate:
        separate(job, network, extra)
    record = {
        "status": "model_loaded" if args.validate else "complete",
        "model": job["model"]["id"],
        "input": job["input"],
        "input_sha256": source_hash,
        "model_sha256": expected_model,
        "references": job.get("references", {}),
        "prompts": job.get("targets", []),
        "reference_regions": {},
        "text_prompts": {},
        "listening_review": "not_reviewed",
    }
    (output / ("validation.json" if args.validate else "raw-manifest.json")).write_text(
        json.dumps(record, indent=2) + "\n"
    )
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
