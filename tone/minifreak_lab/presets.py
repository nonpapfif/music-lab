"""Read editable Arturia presets and resolve names against the current library."""

import sqlite3
from pathlib import Path
from typing import Any

from ._preset_codec import (
    DATABASE,
    HEADER,
    LIBRARY,
    MAP_START,
    PLUGIN,
    RESOURCES,
    TOKEN,
    Preset,
    digest,
    enum_label,
    enum_value,
    parameter_definitions,
    read_preset,
    token,
    unwrap_vstpreset,
    version_tuple,
    wrap_vstpreset,
)

__all__ = [
    "DATABASE",
    "HEADER",
    "LIBRARY",
    "MAP_START",
    "PLUGIN",
    "Preset",
    "RESOURCES",
    "TOKEN",
    "catalog",
    "digest",
    "enum_label",
    "enum_value",
    "parameter_definitions",
    "read_preset",
    "resolve_preset",
    "token",
    "unwrap_vstpreset",
    "version_tuple",
    "wrap_vstpreset",
]


def catalog(database: Path = DATABASE) -> list[dict[str, Any]]:
    with sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            "SELECT p.name, p.file_path, p.instrument_version, p.comment, "
            "t.name AS category, s.name AS subtype, b.name AS bank "
            "FROM Preset_Id p JOIN Instruments i ON p.instrument_key=i.key_id "
            "LEFT JOIN Types_V2 t ON p.type_v2=t.key_id "
            "LEFT JOIN Subtypes_V2 s ON p.subtype_v2=s.key_id "
            "LEFT JOIN Packs b ON p.pack=b.key_id "
            "WHERE i.name='MiniFreak V' ORDER BY p.name, p.file_path"
        ).fetchall()
    return [dict(row) for row in rows]


def resolve_preset(value: str) -> Path:
    path = Path(value).expanduser()
    if path.is_file():
        return path.resolve()
    matches = [r for r in catalog() if r["name"].casefold() == value.casefold()]
    if len(matches) != 1:
        raise ValueError(f"Expected one preset named {value!r}; found {len(matches)}. Use a path.")
    path = Path(matches[0]["file_path"])
    if not path.is_file():
        raise FileNotFoundError(path)
    return path
