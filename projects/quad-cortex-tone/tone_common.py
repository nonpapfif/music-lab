"""Pure tone utilities shared by the gear modules and ToneDesk."""

import hashlib
import os
import unicodedata
from pathlib import Path


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def local_path(variable: str, default: Path) -> Path:
    return Path(os.environ.get(variable, str(default))).expanduser().absolute()


def tone_model_paths(music: Path, profiles: Path) -> tuple[Path, Path, Path, Path]:
    examples = profiles / "model-examples.json"
    if not examples.is_file():
        examples = examples.with_name("model_examples.json")
    runtime = music / "tone-desk" / ".runtime"
    return (
        examples,
        runtime,
        local_path("TONEDESK_MODEL_DIR", runtime / "model-7b"),
        local_path("TONEDESK_MODEL_PYTHON", runtime / "venv/bin/python"),
    )


def normalized(value: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", value).casefold() if c.isalnum())


def shifted(value: float, offset: float) -> float:
    return round(min(1.0, max(0.0, value + offset)), 5)


def music_asset(root: Path, relative: str) -> Path:
    """Resolve profile paths using the names of the existing asset directories."""
    parts = Path(relative).parts
    if not parts:
        return root
    top = {
        "MusicCopyLab": "rearrange",
        "Mantra - KICK BACK and Universe Reference": "mantra-kick-back-and-universe-reference",
    }.get(parts[0], parts[0])
    canonical = root.joinpath(top, *parts[1:])
    return canonical if canonical.exists() else root / relative
