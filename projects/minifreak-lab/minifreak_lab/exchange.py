"""Editable JSON packages and lossless native/.mnfx reconstruction."""

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any
from zipfile import ZIP_STORED, ZipFile, ZipInfo

from .__main__ import output_directory, saved_version, write_json
from .audio import load_native, snapshot
from .presets import (
    LIBRARY,
    Preset,
    digest,
    enum_label,
    enum_value,
    parameter_definitions,
    read_preset,
    token,
)

FORMAT = "minifreak-lab.preset.v1"


def section(key: str) -> str:
    for prefixes, name in (
        (("Osc",), "oscillators"),
        (("Vcf",), "filter"),
        (("Env_", "CycEnv"), "envelopes"),
        (("FX", "Delay_", "Reverb_"), "effects"),
        (("LFO", "Vibrato_"), "modulators"),
        (("Mx_", "Macro"), "routing_and_macros"),
        (("Gen_",), "voices"),
        (("Seq", "Arp", "Note_", "Velo_", "Gate_", "Pitch_", "Slide_", "Autom"), "sequence"),
    ):
        if key.startswith(prefixes):
            return name
    return "other_state"


def decoded(preset: Preset, definitions: dict[str, Any]) -> dict[str, float | str]:
    version = saved_version(preset)
    result: dict[str, float | str] = {}
    for key, value in preset.values.items():
        label = enum_label(definitions[key], value, version) if key in definitions else None
        result[key] = value if label is None else label
    return result


def document(
    preset: Preset,
    definitions: dict[str, Any],
    source_path: str,
    definitions_path: str,
    definitions_hash: str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    groups: dict[str, dict[str, float | str]] = {}
    for key, value in decoded(preset, definitions).items():
        groups.setdefault(section(key), {})[key] = value
    order = (
        "oscillators",
        "filter",
        "envelopes",
        "effects",
        "modulators",
        "voices",
        "routing_and_macros",
        "sequence",
        "other_state",
    )
    groups = {key: groups[key] for key in order if key in groups}
    return {
        "format": FORMAT,
        "name": preset.name,
        "source": {
            "path": source_path,
            "sha256": digest(preset.data),
            "saved_version": saved_version(preset),
        },
        "definitions": {"path": definitions_path, "sha256": definitions_hash},
        "metadata": metadata,
        "parameters": groups,
    }


def flatten(doc: dict[str, Any]) -> dict[str, Any]:
    groups = doc.get("parameters")
    if not isinstance(groups, dict):
        raise ValueError("parameters must contain named sections")
    result: dict[str, Any] = {}
    for group, values in groups.items():
        if not isinstance(values, dict):
            raise ValueError(f"Expected parameter object: {group}")
        for key, value in values.items():
            if key in result or section(key) != group:
                raise ValueError(f"Duplicate or misplaced parameter: {key}")
            result[key] = value
    return result


def reconstruct(doc: dict[str, Any], source: Preset, definitions: dict[str, Any]) -> Preset:
    if doc.get("format") != FORMAT:
        raise ValueError("Unsupported editable preset format")
    if doc["source"]["sha256"] != digest(source.data):
        raise ValueError("Source template hash mismatch")
    if doc["source"]["saved_version"] != saved_version(source):
        raise ValueError("Source version mismatch")
    name = doc.get("name")
    if not isinstance(name, str):
        raise ValueError("Preset name must be text")
    requested = flatten(doc)
    baseline = decoded(source, definitions)
    if requested.keys() != baseline.keys():
        raise ValueError("Parameters were added or removed; edit values only")
    changes = {}
    for key, value in requested.items():
        old = baseline[key]
        if isinstance(old, str):
            if not isinstance(value, str):
                raise ValueError(f"Expected an enum name: {key}")
        elif isinstance(value, bool) or not isinstance(value, (float, int)):
            raise ValueError(f"Expected a number: {key}")
        elif not math.isfinite(value):
            raise ValueError(f"Expected a finite number: {key}")
        if value == old:
            continue
        changes[key] = (
            enum_value(definitions[key], value, saved_version(source))
            if isinstance(value, str)
            else float(value)
        )
    return source.change(changes, name if name != source.name else None)


def load_document(path: Path) -> tuple[dict[str, Any], Preset, dict[str, Any]]:
    doc = json.loads(path.read_text())
    source_path = path.parent / doc["source"]["path"]
    source = read_preset(source_path)
    definition_data = (path.parent / doc["definitions"]["path"]).read_bytes()
    if digest(definition_data) != doc["definitions"]["sha256"]:
        raise ValueError("Parameter definitions hash mismatch")
    return doc, source, json.loads(definition_data)


def mnfx_member(preset: Preset) -> str:
    length, _, end = token(preset.data, preset.name_end + 1)
    bank = preset.data[end + 1 : end + 1 + int(length)].decode("utf-8")
    for value in (bank, preset.name):
        if not value or value in (".", "..") or any(c in value for c in "/\\\0"):
            raise ValueError("Bank and name must be safe archive path components")
    return f"MiniFreak/User/{bank}/{preset.name}"


def write_mnfx(path: Path, preset: Preset) -> None:
    # MiniFreak V rejected deflate archives; its own export uses stored entries.
    info = ZipInfo(mnfx_member(preset))
    info.compress_type = ZIP_STORED
    info.create_system = 0
    info.create_version = 0
    info.extract_version = 0
    with ZipFile(path, "x") as archive:
        archive.writestr(info, preset.data)
    with ZipFile(path) as archive:
        if archive.read(info.filename) != preset.data:
            raise RuntimeError("MNFX archive round trip failed")


def convert(audit: Path, destination: Path) -> None:
    rows = json.loads((audit / "catalog.json").read_text())
    catalog = {str(Path(r["file_path"]).relative_to(LIBRARY)): r for r in rows}
    manifest = json.loads((audit / "manifest.json").read_text())
    definitions = parameter_definitions(audit / "resources")
    destination = output_directory(destination)
    definitions_file = destination / "parameters.json"
    write_json(definitions_file, definitions)
    definitions_hash = digest(definitions_file.read_bytes())
    entries = []
    for item in manifest:
        relative = Path(item["path"])
        if relative.suffix == ".xml":
            continue
        original_path = audit / "originals" / relative
        if digest(original_path.read_bytes()) != item["sha256"]:
            raise ValueError(f"Audit source hash mismatch: {relative}")
        runtime_path = audit / "analysis" / relative
        runtime_path = runtime_path.with_name(runtime_path.name + ".vstpreset")
        if runtime_path.exists():
            report = json.loads(runtime_path.with_suffix(".json").read_text())
            if report["vstpreset_sha256"] != digest(runtime_path.read_bytes()):
                raise ValueError(f"Audited VST3 hash mismatch: {relative}")
            preset = read_preset(runtime_path)
            basis = "audited_engine_state"
        else:
            preset = read_preset(original_path)
            basis = "original_native_state"
        template = destination / "templates" / relative
        template.parent.mkdir(parents=True, exist_ok=True)
        template.write_bytes(preset.data)
        output = destination / "presets" / relative
        output = output.with_name(output.name + ".json")
        output.parent.mkdir(parents=True, exist_ok=True)
        metadata = dict(catalog.get(str(relative), {}))
        metadata.update({"basis": basis, "original_sha256": item["sha256"]})
        doc = document(
            preset,
            definitions,
            os.path.relpath(template, output.parent),
            os.path.relpath(definitions_file, output.parent),
            definitions_hash,
            metadata,
        )
        write_json(output, doc)
        rebuilt = reconstruct(json.loads(output.read_text()), preset, definitions)
        if rebuilt.data != preset.data:
            raise RuntimeError(f"JSON round trip failed: {relative}")
        archive_path = destination / "mnfx" / relative
        archive_path = archive_path.with_name(archive_path.name + ".mnfx")
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        write_mnfx(archive_path, rebuilt)
        entries.append(
            {
                "id": str(relative),
                "name": preset.name,
                "kind": "factory" if str(relative) in catalog else "tutorial",
                "bank": metadata.get("bank", relative.parent.name),
                "category": metadata.get("category"),
                "subtype": metadata.get("subtype"),
                "json": str(output.relative_to(destination)),
                "mnfx": str(archive_path.relative_to(destination)),
                "parameter_count": len(preset.values),
                "source_sha256": digest(preset.data),
                "json_sha256": digest(output.read_bytes()),
                "mnfx_sha256": digest(archive_path.read_bytes()),
                "round_trip": "byte_identical",
                "basis": basis,
            }
        )
    write_json(
        destination / "library.json",
        {
            "format": "minifreak-lab.library.v1",
            "presets": entries,
            "count": len(entries),
            "factory_count": sum(p["kind"] == "factory" for p in entries),
            "scope": "All parameter-map fields; opaque state preserved in required templates",
        },
    )
    print(f"Converted and round-trip checked {len(entries)} presets: {destination}")


def build(path: Path, destination: Path) -> None:
    doc, source, definitions = load_document(path)
    changed = reconstruct(doc, source, definitions)
    if changed.name == source.name:
        raise ValueError("Choose a new name in the JSON before exporting an edited preset")
    mnfx_member(changed)
    expected = decoded(changed, definitions)
    edited_keys = [k for k in changed.values if changed.values[k] != source.values[k]]
    plugin = load_native(changed)
    current = snapshot(plugin)
    actual = decoded(current, definitions)
    checks = []
    for key in edited_keys:
        left, right = expected[key], actual.get(key)
        match = (
            left == right
            if isinstance(left, str)
            else (isinstance(right, (float, int)) and math.isclose(left, right, abs_tol=0.0002))
        )
        checks.append({"parameter": key, "expected": left, "actual": right, "match": match})
    if not all(c["match"] for c in checks):
        raise RuntimeError(f"The engine did not retain all edits: {checks}")
    destination = output_directory(destination)
    write_mnfx(destination / "preset.mnfx", changed)
    (destination / "preset.native").write_bytes(changed.data)
    vst_path = destination / "preset.vstpreset"
    vst_path.write_bytes(plugin.preset_data)
    reloaded = snapshot(load_native(read_preset(vst_path)))
    if reloaded.name != changed.name:
        raise RuntimeError("VST3 reload name mismatch")
    for key in edited_keys:
        if not math.isclose(reloaded.values[key], current.values[key], abs_tol=0.0002):
            raise RuntimeError(f"VST3 reload mismatch: {key}")
    write_json(
        destination / "build.json",
        {
            "input": str(path.resolve()),
            "name": changed.name,
            "edited_parameters": checks,
            "engine_edits_verified": True,
            "vst_reload_verified": True,
            "mnfx_sha256": digest((destination / "preset.mnfx").read_bytes()),
            "standalone_import_status": "not_checked_for_this_file",
            "listening_status": "not_reviewed",
            "hardware_status": "not_checked",
        },
    )
    print(f"Built .mnfx and .vstpreset; verified {len(checks)} edits: {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    conversion = commands.add_parser("convert")
    conversion.add_argument("--audit", type=Path, required=True)
    conversion.add_argument("--out", type=Path, required=True)
    compilation = commands.add_parser("build")
    compilation.add_argument("preset", type=Path)
    compilation.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "convert":
        convert(args.audit, args.out)
    else:
        build(args.preset, args.out)


if __name__ == "__main__":
    main()
