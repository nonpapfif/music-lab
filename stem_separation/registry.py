"""Resolve portable local separation model paths without changing absolute identities."""

import json
from pathlib import Path
from typing import Any

from .runtime import RESOURCES, ROOT, assets_root

DEFAULT_REGISTRY = (
    ROOT / "config/separation-models.json"
    if __package__ == "musiccopy.separation"
    else RESOURCES / "separation-models.json"
)


def read_models(path: Path) -> list[dict[str, Any]]:
    if not path.exists() and path.resolve() == DEFAULT_REGISTRY.resolve():
        path = RESOURCES / "separation-models.json"
    models: list[dict[str, Any]] = json.loads(path.read_text())["models"]
    root = assets_root()
    for model in models:
        for key in ("model_dir", "config", "checkpoint"):
            if key in model:
                model[key] = str(root / model[key])
        for asset in model.get("assets", []):
            asset["path"] = str(root / asset["path"])
    return models
