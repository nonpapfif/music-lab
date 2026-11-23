"""Read observed Arturia archives without rewriting unknown state fields."""

import hashlib
import math
import re
import sqlite3
import struct
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LIBRARY = Path("/Library/Arturia/Presets/MiniFreak V")
RESOURCES = Path("/Library/Arturia/MiniFreak V/resources")
DATABASE = Path("/Library/Arturia/Presets/db.db3")
PLUGIN = Path("/Library/Arturia/MiniFreak V/MiniFreak V.vst3")
HEADER = b"22 serialization::archive 10 0 7 0 7 "
MAP_START = re.compile(rb" (\d+) 0 0 0 (?=8 (?:AftCurve|Arp_Mode) )")
TOKEN = re.compile(rb"\S+")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def token(data: bytes, position: int) -> tuple[bytes, int, int]:
    match = TOKEN.match(data, position)
    if match is None:
        raise ValueError(f"Expected token at byte {position}")
    return match[0], match.start(), match.end()


@dataclass
class Preset:
    data: bytes
    name: str
    values: dict[str, float]
    spans: dict[str, tuple[int, int]]
    name_end: int

    @classmethod
    def parse(cls, data: bytes) -> "Preset":
        if not data.startswith(HEADER):
            raise ValueError("Unsupported Arturia archive header")
        length, _, end = token(data, len(HEADER))
        name_end = end + 1 + int(length)
        name = data[end + 1 : name_end].decode("utf-8")
        matches = list(MAP_START.finditer(data))
        if len(matches) != 1:
            raise ValueError("Expected one supported parameter map")
        match = matches[0]
        count = int(match[1])
        if not 1 <= count <= 20000:
            raise ValueError("Invalid parameter count")
        position = match.end()
        values: dict[str, float] = {}
        spans: dict[str, tuple[int, int]] = {}
        for _ in range(count):
            size, _, end = token(data, position)
            key_end = end + 1 + int(size)
            key = data[end + 1 : key_end].decode("ascii")
            if data[key_end : key_end + 1] != b" " or not key:
                raise ValueError("Invalid parameter name length")
            raw, start, end = token(data, key_end + 1)
            value = float(raw)
            if key in values or not math.isfinite(value):
                raise ValueError(f"Invalid or duplicate parameter: {key}")
            values[key] = value
            spans[key] = (start, end)
            position = end + 1
        if not {"Osc1_Type", "Vcf_Cutoff", "Env_Attack"} <= values.keys():
            raise ValueError("Required MiniFreak parameters are missing")
        return cls(data, name, values, spans, name_end)

    def change(self, changes: dict[str, float], name: str | None = None) -> "Preset":
        replacements: list[tuple[int, int, bytes]] = []
        for key, value in changes.items():
            if key not in self.spans:
                raise ValueError(f"Unknown parameter: {key}")
            if isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Expected normalized value in [0, 1]: {key}")
            start, end = self.spans[key]
            replacements.append((start, end, format(value, ".9g").encode("ascii")))
        if name is not None:
            encoded = name.encode("utf-8")
            if not encoded or len(encoded) > 64 or any(ord(c) < 32 for c in name):
                raise ValueError(
                    "Preset name must be 1 to 64 UTF-8 bytes without control characters"
                )
            replacements.append(
                (len(HEADER), self.name_end, str(len(encoded)).encode() + b" " + encoded)
            )
        data = self.data
        for start, end, replacement in sorted(replacements, reverse=True):
            data = data[:start] + replacement + data[end:]
        return Preset.parse(data)


def wrap_vstpreset(native: bytes, template: bytes) -> bytes:
    """Use the installed plugin's class ID and observed component/controller layout."""
    if len(template) < 48 or template[:4] != b"VST3":
        raise ValueError("Invalid VST3 template")
    Preset.parse(native)
    size = len(native)
    table = b"List" + struct.pack("<i", 2)
    table += struct.pack("<4sqq", b"Comp", 48, size)
    table += struct.pack("<4sqq", b"Cont", 48 + size, size)
    return template[:40] + struct.pack("<q", 48 + size * 2) + native + native + table


def unwrap_vstpreset(data: bytes) -> bytes:
    if len(data) < 48 or data[:4] != b"VST3":
        raise ValueError("Invalid VST3 preset header")
    offset = struct.unpack_from("<q", data, 40)[0]
    if offset < 48 or offset + 8 > len(data) or data[offset : offset + 4] != b"List":
        raise ValueError("Invalid VST3 chunk list")
    count = struct.unpack_from("<i", data, offset + 4)[0]
    if not 1 <= count <= 100 or offset + 8 + 20 * count > len(data):
        raise ValueError("Invalid VST3 chunk count")
    components = []
    for index in range(count):
        tag, start, size = struct.unpack_from("<4sqq", data, offset + 8 + 20 * index)
        if start < 48 or size < 0 or start + size > offset:
            raise ValueError("Invalid VST3 chunk bounds")
        if tag == b"Comp":
            components.append(data[start : start + size])
    if len(components) != 1:
        raise ValueError("Expected one VST3 component")
    return components[0]


def read_preset(path: Path) -> Preset:
    data = path.read_bytes()
    if data.startswith(b"VST3"):
        data = unwrap_vstpreset(data)
    return Preset.parse(data)


def catalog(database: Path = DATABASE) -> list[dict[str, Any]]:
    with sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro&immutable=1", uri=True) as connection:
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


def parameter_definitions(resources: Path = RESOURCES) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for filename in ("minifreak_vst_params.xml", "minifreak_internal_params.xml"):
        root = ET.parse(resources / filename).getroot()
        lists = {item.attrib["name"]: item for item in root.findall("item_list")}
        for parameter in root.findall("param"):
            variants: dict[str, list[str]] = {}
            for reference in parameter.findall("item_list"):
                items = lists[reference.attrib["name"]].findall("item")
                variants[reference.attrib["version"]] = [i.get("text", "") for i in items]
            result[parameter.attrib["name"]] = {
                "label": parameter.get("display_name", parameter.attrib["name"]),
                "description": parameter.get("text_desc", ""),
                "items": [i.get("text", "") for i in parameter.findall("item")],
                "versions": variants,
                "source": str(resources / filename),
            }
    return result


def version_tuple(version: str) -> tuple[int, ...]:
    parts = version.split(".")
    if not parts or not all(part.isdecimal() for part in parts):
        raise ValueError(f"Invalid version: {version}")
    return tuple(int(part) for part in parts)


def enum_label(definition: dict[str, Any], value: float, version: str) -> str | None:
    items = definition["items"]
    if definition["versions"]:
        applicable = [
            v for v in definition["versions"] if version_tuple(v) <= version_tuple(version)
        ]
        if not applicable:
            return None
        items = definition["versions"][max(applicable, key=version_tuple)]
    if not items or any(not item for item in items) or not 0 <= value <= 1:
        return None
    return str(items[round(value * (len(items) - 1))])


def enum_value(definition: dict[str, Any], label: str, version: str) -> float:
    items = definition["items"]
    if definition["versions"]:
        applicable = [
            v for v in definition["versions"] if version_tuple(v) <= version_tuple(version)
        ]
        if not applicable:
            raise ValueError(f"No enum definition for version {version}")
        items = definition["versions"][max(applicable, key=version_tuple)]
    if len(items) < 2 or label not in items:
        raise ValueError(f"Unknown enum label: {label}")
    return int(items.index(label)) / (len(items) - 1)
