"""Optional legacy librosa beat and ten-second signal measurements."""

import json
from pathlib import Path
from typing import Any

from .legacy_audio import file_hash
from .legacy_measurements import measure


def write(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def features(source: Path, target: Path) -> None:
    measurements = measure(source)
    write(target, {"source_sha256": file_hash(source), **measurements})
