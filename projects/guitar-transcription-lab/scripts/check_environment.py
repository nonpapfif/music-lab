from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from scipy.optimize import nnls


def check_environment() -> dict[str, Any]:
    packages = ("numpy", "scipy", "soundfile", "librosa", "torch", "mir_eval", "mido")
    versions = {name: importlib.metadata.version(name) for name in packages}
    solution, residual = nnls(np.eye(3), np.array([0.2, 0.0, 0.8]))
    if not np.allclose(solution, [0.2, 0.0, 0.8]) or residual > 1e-8:
        raise RuntimeError("NNLS check failed")
    if not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS is not available")
    torch.manual_seed(0)
    model = torch.nn.Conv1d(1, 4, kernel_size=5).to("mps")
    loss = model(torch.randn(2, 1, 512, device="mps")).square().mean()
    loss.backward()
    torch.mps.synchronize()
    if not all(p.grad is not None and bool(p.grad.isfinite().all()) for p in model.parameters()):
        raise RuntimeError("MPS backward check failed")
    tools = {}
    for name in ("ffmpeg", "ffprobe"):
        executable = shutil.which(name)
        if executable is None:
            raise RuntimeError(f"Missing executable: {name}")
        result = subprocess.run(
            [executable, "-version"], check=True, capture_output=True, text=True
        )
        tools[name] = {"path": executable, "version": result.stdout.splitlines()[0]}
    return {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "packages": versions,
        "libsndfile": sf.__libsndfile_version__,
        "ffmpeg_tools": tools,
        "nnls_check": "passed",
        "mps_conv_backward_check": "passed",
        "model_training_started": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check the local research runtime")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = check_environment()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Environment checks passed: {args.output}")
