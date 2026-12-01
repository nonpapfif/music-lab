"""Pure tone utilities shared by the gear modules and ToneDesk."""

import unicodedata
from pathlib import Path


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
