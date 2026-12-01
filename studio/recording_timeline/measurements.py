"""Optional legacy librosa beat and ten-second signal measurements."""

import json
from pathlib import Path
from typing import Any

from acoustic.file_identity import file_sha256 as file_hash
from acoustic.legacy_measurements import measure


def write(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def features(source: Path, target: Path) -> None:
    measurements = measure(source)
    write(target, {"source_sha256": file_hash(source), **measurements})
