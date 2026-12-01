"""Resolve portable local separation model paths without changing absolute identities."""

import json
from pathlib import Path
from typing import Any

from .runtime import RESOURCES, ROOT, assets_root

DEFAULT_REGISTRY = ROOT / "config/separation-models.json"
PACKAGED_REGISTRY = RESOURCES / "separation-models.json"
OLD_PACKAGED_REGISTRY = (
    "projects",
    "stem-analysis",
    "stem_separation",
    "config",
    "separation-models.json",
)


def read_models(path: Path) -> list[dict[str, Any]]:
    root = assets_root()
    if not path.exists() and (
        path.resolve() == DEFAULT_REGISTRY.resolve()
        or path.resolve().parts[-len(OLD_PACKAGED_REGISTRY) :] == OLD_PACKAGED_REGISTRY
    ):
        path = PACKAGED_REGISTRY
    models: list[dict[str, Any]] = json.loads(path.read_text())["models"]
    for model in models:
        for key in ("model_dir", "config", "checkpoint"):
            if key in model:
                model[key] = str(root / model[key])
        for asset in model.get("assets", []):
            asset["path"] = str(root / asset["path"])
    return models
