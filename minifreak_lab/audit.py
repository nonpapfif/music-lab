"""Back up installed presets and compare parsed values with the real VST3 engine."""

import argparse
import json
import math
import shutil
import sqlite3
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

from .__main__ import analysis, output_directory, write_json
from .audio import load_native, plugin_version, snapshot
from .presets import (
    DATABASE,
    LIBRARY,
    RESOURCES,
    catalog,
    digest,
    parameter_definitions,
    read_preset,
)


def inspect_engine(source: Path, destination: Path) -> dict[str, Any]:
    original = read_preset(source)
    definitions = parameter_definitions()
    source_analysis = analysis(original, definitions)
    plugin = load_native(original)
    current = snapshot(plugin)
    runtime_analysis = analysis(current, definitions)
    reference = ET.parse(RESOURCES / "Reference_ParamNames.xml").getroot()
    mapping: dict[str, list[str]] = {}
    for parameter in reference.findall("vst/param"):
        mapping.setdefault(parameter.attrib["display_name"], []).append(parameter.attrib["name"])
    checks = []
    unmapped = []
    for python_name, parameter in plugin.parameters.items():
        candidates = mapping.get(parameter.name, [])
        if len(candidates) != 1 or candidates[0] not in current.values:
            unmapped.append({"python_name": python_name, "display_name": parameter.name})
            continue
        key = candidates[0]
        actual = float(parameter.raw_value)
        expected = current.values[key]
        check: dict[str, Any] = {
            "parameter": key,
            "host_name": parameter.name,
            "host_raw": actual,
            "parsed_runtime_raw": expected,
            "host_text": parameter.string_value,
            "raw_match": math.isclose(actual, expected, abs_tol=0.000002),
        }
        original_label = source_analysis["parameters"].get(key, {}).get("enum")
        runtime_label = runtime_analysis["parameters"].get(key, {}).get("enum")
        if original_label is not None and parameter.type is str:
            check["source_enum"] = original_label
            check["source_enum_match"] = original_label == parameter.string_value
        if runtime_label is not None and parameter.type is str:
            check["runtime_enum"] = runtime_label
            check["runtime_enum_match"] = runtime_label == parameter.string_value
        checks.append(check)
    changes = {
        key: {"source": value, "runtime": current.values[key]}
        for key, value in original.values.items()
        if key in current.values and not math.isclose(value, current.values[key], abs_tol=0.000002)
    }
    failures = [
        check
        for check in checks
        if not all(
            check.get(field, True)
            for field in ("raw_match", "source_enum_match", "runtime_enum_match")
        )
    ]
    result = {
        "name": original.name,
        "source": str(source),
        "source_sha256": digest(original.data),
        "source_analysis": source_analysis,
        "source_parameters": original.values,
        "runtime_analysis": runtime_analysis,
        "runtime_parameters": current.values,
        "engine_checks": checks,
        "engine_check_count": len(checks),
        "engine_failures": failures,
        "unmapped_host_parameters": unmapped,
        "load_time_value_changes": changes,
        "engine_status": "passed" if checks and not failures else "review_required",
        "gui_status": "not_checked",
        "listening_status": "not_reviewed",
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.with_name(destination.name + ".vstpreset").write_bytes(plugin.preset_data)
    result["vstpreset_sha256"] = digest(
        destination.with_name(destination.name + ".vstpreset").read_bytes()
    )
    write_json(destination.with_name(destination.name + ".json"), result)
    return result


def run(destination: Path) -> None:
    rows = catalog()
    files = sorted(path for path in LIBRARY.rglob("*") if path.is_file())
    destination = output_directory(destination)
    original_root = destination / "originals"
    manifest: list[dict[str, Any]] = []
    for path in files:
        relative = path.relative_to(LIBRARY)
        data = path.read_bytes()
        target = original_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        if digest(target.read_bytes()) != digest(data):
            raise RuntimeError(f"Backup mismatch: {relative}")
        manifest.append({"path": str(relative), "sha256": digest(data), "size": len(data)})
    write_json(destination / "manifest.json", manifest)
    write_json(destination / "catalog.json", rows)
    resource_output = destination / "resources"
    resource_output.mkdir()
    for name in (
        "minifreak_vst_params.xml",
        "minifreak_internal_params.xml",
        "Reference_ParamNames.xml",
    ):
        shutil.copy2(RESOURCES / name, resource_output / name)
    with sqlite3.connect(f"{DATABASE.as_uri()}?mode=ro", uri=True) as source_db:
        with sqlite3.connect(destination / "catalog.db3") as backup_db:
            source_db.backup(backup_db)
    finish(destination)


def finish(destination: Path) -> None:
    rows = json.loads((destination / "catalog.json").read_text())
    manifest = json.loads((destination / "manifest.json").read_text())
    original_root = destination / "originals"
    summary: dict[str, Any] = {
        "plugin_version": plugin_version(),
        "factory_presets": len(rows),
        "banks": dict(Counter(row["bank"] for row in rows)),
        "backup_files": len(manifest),
        "presets": [],
        "scope": "Host-exposed parameter values and enums; GUI checks tracked separately",
    }
    for index, row in enumerate(rows, 1):
        relative = Path(row["file_path"]).relative_to(LIBRARY)
        target = destination / "analysis" / relative
        try:
            report_path = target.with_name(target.name + ".json")
            if not report_path.exists():
                completed = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "minifreak_lab.audit",
                        "--source",
                        str(original_root / relative),
                        "--report",
                        str(target),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                if completed.returncode:
                    raise RuntimeError(
                        f"Worker exited {completed.returncode}: {completed.stderr[-1000:]}"
                    )
            result = json.loads(report_path.read_text())
            if result["source_sha256"] != digest((original_root / relative).read_bytes()):
                raise RuntimeError("Existing report source hash mismatch")
            vst_path = target.with_name(target.name + ".vstpreset")
            if result["vstpreset_sha256"] != digest(vst_path.read_bytes()):
                raise RuntimeError("Existing report VST3 hash mismatch")
            summary["presets"].append(
                {
                    "name": result["name"],
                    "bank": row["bank"],
                    "report": str(target.with_name(target.name + ".json").relative_to(destination)),
                    "status": result["engine_status"],
                    "check_count": result["engine_check_count"],
                    "failures": result["engine_failures"],
                }
            )
        except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            summary["presets"].append(
                {
                    "name": row["name"],
                    "bank": row["bank"],
                    "status": "failed",
                    "error": str(error),
                }
            )
            print(f"ERROR {row['name']}: {error}", flush=True)
        if index % 10 == 0 or index == len(rows):
            write_json(destination / "summary.json", summary)
            print(f"Compared {index}/{len(rows)} presets", flush=True)
    summary["source_files_unchanged"] = all(
        digest((LIBRARY / item["path"]).read_bytes()) == item["sha256"] for item in manifest
    )
    summary["status_counts"] = dict(Counter(item["status"] for item in summary["presets"]))
    write_json(destination / "summary.json", summary)
    print(json.dumps(summary["status_counts"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--resume", type=Path)
    mode.add_argument("--source", type=Path)
    parser.add_argument("--report", type=Path)
    arguments = parser.parse_args()
    if arguments.source:
        if not arguments.report:
            parser.error("--source requires --report")
        inspect_engine(arguments.source, arguments.report)
    elif arguments.resume:
        finish(arguments.resume)
    else:
        run(arguments.out)
