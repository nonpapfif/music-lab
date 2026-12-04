"""Select the validated live clock without touching the normal Studio estimator."""

import json
import os
import subprocess
from pathlib import Path

from acoustic.clock_features import Audio
from acoustic.live_beat_worker import MODEL_SHA256, MODEL_VERSION
from acoustic.live_onsets import robust_grid
from acoustic.live_rhythm import Grid, from_events, has_activity
from acoustic.rhythm import _grid
from stem_separation.runtime import ROOT, assets_root


def live_grid(x: Audio, source: Path, meter: int, method: str) -> Grid:
    if method in ("auto", "beat-this"):
        configured = os.environ.get("MCOPY_BEAT_PYTHON")
        python = (
            Path(configured).expanduser().absolute()
            if configured
            else assets_root() / "environments/beat-tracking/bin/python"
        )
        checkpoint = assets_root() / "models/transcription/beat_this-final0.ckpt"
        if python.is_file() and checkpoint.is_file():
            if has_activity(x):
                env = {**os.environ, "OMP_NUM_THREADS": "2", "VECLIB_MAXIMUM_THREADS": "2"}
                env.pop("PYTHONPATH", None)
                env.pop("PYTHONHOME", None)
                result = subprocess.run(
                    [str(python), "-m", "acoustic.live_beat_worker", str(source), str(checkpoint)],
                    cwd=ROOT,
                    env=env,
                    check=False,
                    capture_output=True,
                    text=True,
                )
                if result.returncode:
                    detail = result.stderr.strip().splitlines()
                    raise RuntimeError(
                        f"Beat This worker exited {result.returncode}: "
                        f"{detail[-1] if detail else 'no error detail'}"
                    )
                raw = json.loads(result.stdout)
                if raw["model_sha256"] != MODEL_SHA256 or raw["model_version"] != MODEL_VERSION:
                    raise ValueError("Unexpected Beat This runtime receipt")
                candidate = from_events(x, raw["raw_beats"], raw["raw_downbeats"], meter)
                if candidate is not None:
                    candidate[-1].update(
                        model_sha256=raw["model_sha256"], model_version=raw["model_version"]
                    )
                    return candidate
            if method == "beat-this":
                raise ValueError("Beat This did not produce a coherent beat and downbeat clock")
        elif configured or method == "beat-this":
            raise FileNotFoundError(
                f"Beat This requires {python} and {checkpoint}; see recording-timeline usage"
            )
    return robust_grid(x, meter) or _grid(x, None, meter, None)
