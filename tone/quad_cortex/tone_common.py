"""Pure Quad Cortex recipe utilities."""

import unicodedata


def normalized(value: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", value).casefold() if c.isalnum())


def shifted(value: float, offset: float) -> float:
    return round(min(1.0, max(0.0, value + offset)), 5)
