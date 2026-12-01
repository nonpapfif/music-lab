"""Freeze, render, and summarize a finite one-parameter MiniFreak calibration."""

import argparse
import json
import math
import os
import plistlib
import random
import subprocess
import sys
from pathlib import Path
from statistics import median
from typing import Any
from zipfile import ZipFile

from pedalboard.io import AudioFile

from .__main__ import output_directory, saved_version, write_json
from .acoustics import measure
from .audio import load_native, plugin_version, snapshot
from .exchange import load_document, mnfx_member
from .intent import VOCABULARY
from .presets import PLUGIN, Preset, digest, enum_label

PROJECT = Path(__file__).absolute().parent.parent
DEFAULT_LIBRARY = Path(
    os.environ.get(
        "MINIFREAK_READABLE_LIBRARY", PROJECT / "outputs/readable-library-2026-11-09"
    )
).expanduser()
PROTOCOL = Path(__file__).with_name("data") / "tone-protocol.json"
DEFAULT_ID = "Factory/Factory/Default"
METRICS = {
    "cutoff_low": "centroid_hz",
    "cutoff_high": "centroid_hz",
    "attack_low": "attack_10_90_seconds",
    "attack_high": "attack_10_90_seconds",
    "release_low": "release_to_minus_20db_seconds",
    "release_high": "release_to_minus_20db_seconds",
    "reverb_on": "late_tail_relative_energy",
}
STATUSES = {
    "ok",
    "silence",
    "nonfinite",
    "preview_clip",
    "plugin_error",
    "timeout",
    "external_input_required",
}


def read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_bytes())
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return data


def sha(path: Path) -> str:
    return digest(path.read_bytes())


def plugin_identity() -> dict[str, str]:
    info = PLUGIN / "Contents/Info.plist"
    executable = plistlib.loads(info.read_bytes())["CFBundleExecutable"]
    return {
        "path": str(PLUGIN),
        "version": plugin_version(),
        "info_sha256": sha(info),
        "executable_sha256": sha(PLUGIN / "Contents/MacOS" / executable),
    }


def freeze(library: Path, recipes: Path, output: Path) -> Path:
    protocol = read_json(PROTOCOL)
    manifest_path = library / "library.json"
    manifest = read_json(manifest_path)
    source_entry = [entry for entry in manifest["presets"] if entry["id"] == DEFAULT_ID]
    if len(source_entry) != 1:
        raise ValueError("Expected one Default source in the readable library")
    source_entry = source_entry[0]
    source_doc = library / source_entry["json"]
    if sha(source_doc) != source_entry["json_sha256"]:
        raise ValueError("Readable library Default JSON hash mismatch")
    doc, default, definitions = load_document(source_doc)
    if sha(source_doc.parent / doc["source"]["path"]) != source_entry["source_sha256"]:
        raise ValueError("Readable library Default template hash mismatch")
    definition_path = source_doc.parent / doc["definitions"]["path"]
    if (
        enum_label(definitions["FX3_Type"], default.values["FX3_Type"], saved_version(default))
        != "Reverb"
    ):
        raise ValueError("Frozen protocol requires Reverb already assigned to Default FX3")
    identity = plugin_identity()
    if identity["version"] != protocol["expected_plugin_version"]:
        raise ValueError("Installed MiniFreak version does not match the frozen protocol")
    output = output_directory(output)
    inputs = output / "inputs"
    inputs.mkdir()
    files = {
        "library.json": manifest_path,
        "parameters.json": definition_path,
        "Default.json": source_doc,
        "Default.native": source_doc.parent / doc["source"]["path"],
        "protocol.json": PROTOCOL,
        "tone-vocabulary.json": VOCABULARY,
    }
    frozen: dict[str, dict[str, str]] = {}
    for family, config in protocol["families"].items():
        files[f"{family}.recipe.json"] = recipes / config["recipe"]
    for name, path in files.items():
        target = inputs / name
        target.write_bytes(path.read_bytes())
        frozen[name] = {"source": str(path.resolve()), "sha256": sha(target)}
    families = {}
    cases = []
    states: dict[str, dict[str, Any]] = {}
    for family, config in protocol["families"].items():
        recipe = read_json(inputs / f"{family}.recipe.json")
        if recipe["source"] != "Default":
            raise ValueError(f"Expected a Default recipe: {family}")
        changes = {**recipe["changes"], **protocol["fixed_effect_values"]}
        baseline = default.change(changes)
        if any(baseline.values[f"FX{i}_Enable"] != 0 for i in (1, 2, 3)):
            raise ValueError(f"Expected a dry baseline: {family}")
        families[family] = {"baseline_changes": changes, "notes": config["notes"]}
        states[family] = {}
        level_keys: dict[str, set[float]] = {}
        for state, intervention in protocol["states"].items():
            patch = baseline.change(intervention)
            actual_diff = {
                key: value for key, value in patch.values.items() if value != baseline.values[key]
            }
            if set(actual_diff) != set(intervention):
                raise ValueError(f"Intervention does not have the requested diff: {family}/{state}")
            for key, value in actual_diff.items():
                values = level_keys.setdefault(key, {baseline.values[key]})
                if value in values:
                    raise ValueError(f"Repeated intervention value: {family}/{state}/{key}")
                values.add(value)
            name = f"{family}-{state}.native"
            target = inputs / name
            target.write_bytes(patch.data)
            state_record = {
                "path": f"inputs/{name}",
                "sha256": sha(target),
                "changes_from_baseline": actual_diff,
            }
            states[family][state] = state_record
            for note in config["notes"]:
                for repeat in range(1, protocol["repeats"] + 1):
                    cases.append(
                        {
                            "id": f"{family}-{state}-n{note}-r{repeat}",
                            "family": family,
                            "state": state,
                            "note": note,
                            "repeat": repeat,
                            **state_record,
                        }
                    )
    if len(cases) != 192 or len({case["id"] for case in cases}) != 192:
        raise ValueError("Expected exactly 192 unique calibration cases")
    random.Random(protocol["order_seed"]).shuffle(cases)
    plan = {
        "format": "minifreak-lab.calibration-plan.v1",
        "plugin": identity,
        "protocol": protocol,
        "frozen_inputs": frozen,
        "families": families,
        "states": states,
        "cases": cases,
        "maximum_worker_seconds": len(cases) * protocol["per_case_timeout_seconds"],
        "order_seed_controls": "case ordering only; plugin random state is not controlled",
    }
    plan_path = output / "plan.json"
    write_json(plan_path, plan)
    return plan_path


def checked_plan(path: Path) -> dict[str, Any]:
    plan = read_json(path)
    if plan["format"] != "minifreak-lab.calibration-plan.v1":
        raise ValueError("Unsupported calibration plan")
    for name, record in plan["frozen_inputs"].items():
        if Path(name).name != name or sha(path.parent / "inputs" / name) != record["sha256"]:
            raise ValueError(f"Frozen input hash mismatch: {name}")
    if plan["protocol"] != read_json(path.parent / "inputs/protocol.json"):
        raise ValueError("Frozen protocol does not match the embedded plan")
    return plan


def checked_state(plan_path: Path, state: dict[str, Any]) -> Preset:
    path = (plan_path.parent / state["path"]).resolve()
    if path.parent != (plan_path.parent / "inputs").resolve():
        raise ValueError("Frozen patch must be inside the plan inputs")
    data = path.read_bytes()
    if digest(data) != state["sha256"]:
        raise ValueError("Frozen patch hash mismatch")
    return Preset.parse(data)


def _external_input(preset: Preset, definitions: dict[str, Any]) -> bool:
    # The named vocoder mode is explicit evidence of an external-input effect.
    return any(
        preset.values[f"FX{slot}_Enable"] > 0.5
        and enum_label(
            definitions[f"FX{slot}_Type"], preset.values[f"FX{slot}_Type"], saved_version(preset)
        )
        == "Vocoder (Ext)"
        for slot in (1, 2, 3)
    )


def worker(request_path: Path, result_path: Path) -> None:
    """One process performs one native load; no plugin survives the worker."""
    req = read_json(request_path)
    preset_bytes = Path(req["preset"]).read_bytes()
    if digest(preset_bytes) != req["preset_sha256"]:
        raise ValueError("Worker patch hash mismatch")
    if plugin_identity() != req["plugin"]:
        raise ValueError("Worker plugin identity mismatch")
    preset = Preset.parse(preset_bytes)
    definitions = read_json(Path(req["definitions"]))
    if _external_input(preset, definitions):
        write_json(
            result_path,
            {
                "status": "external_input_required",
                "external_input_evidence": "An enabled FX slot is configured as Vocoder (Ext)",
            },
        )
        return
    if req.get("mnfx"):
        with ZipFile(req["mnfx"]) as archive:
            native = archive.read(mnfx_member(preset))
        if native != preset_bytes:
            raise ValueError("MNFX payload differs from the reconstructed patch")
        preset = Preset.parse(native)
    plugin = load_native(preset)
    loaded = snapshot(plugin)
    evidence: dict[str, Any] = {
        "status": "ok",
        "loaded_sha256": digest(loaded.data),
        "loaded_values": loaded.values,
    }
    mismatches = {
        key: {"expected": expected, "actual": loaded.values.get(key)}
        for key, expected in req["verify_values"].items()
        if key not in loaded.values
        or not math.isclose(loaded.values[key], expected, abs_tol=0.0002)
    }
    if mismatches:
        write_json(
            result_path,
            {
                **evidence,
                "status": "plugin_error",
                "loaded_value_mismatches": mismatches,
            },
        )
        return
    if req.get("vstpreset"):
        path = Path(req["vstpreset"])
        path.write_bytes(plugin.preset_data)
        evidence["vstpreset_sha256"] = sha(path)
    else:
        protocol = req["protocol"]
        note = req["note"]
        audio = plugin(
            [
                ([0x90, note, protocol["velocity"]], protocol["note_on_seconds"]),
                ([0x80, note, 0], protocol["note_off_seconds"]),
            ],
            duration=protocol["duration_seconds"],
            sample_rate=protocol["sample_rate"],
            buffer_size=protocol["buffer_size"],
            reset=True,
        )
        evidence.update(measure(audio, protocol))
        if req.get("preview") and evidence["status"] == "ok":
            path = Path(req["preview"])
            with AudioFile(
                str(path), "w", protocol["sample_rate"], audio.shape[0], bit_depth=24
            ) as preview:
                preview.write(audio * protocol["playback_gain"])
            evidence["preview_sha256"] = sha(path)
    write_json(result_path, evidence)


def invoke_worker(directory: Path, request: dict[str, Any], timeout: int) -> dict[str, Any]:
    request_path = directory / "request.json"
    result_path = directory / "worker.json"
    write_json(request_path, request)
    argv = [
        sys.executable,
        "-m",
        "minifreak_lab.experiments",
        "_worker",
        str(request_path),
        str(result_path),
    ]
    with (directory / "worker.log").open("wb") as log:
        try:
            child = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "timeout_seconds": timeout}
    if child.returncode != 0 or not result_path.is_file():
        return {"status": "plugin_error", "worker_returncode": child.returncode}
    return read_json(result_path)


def worker_request(
    plan_path: Path, plan: dict[str, Any], path: Path, preset: Preset, family: str
) -> dict[str, Any]:
    keys = set(plan["families"][family]["baseline_changes"]) | {"FX3_Type"}
    return {
        "preset": str(path.resolve()),
        "preset_sha256": digest(preset.data),
        "definitions": str((plan_path.parent / "inputs/parameters.json").resolve()),
        "plugin": plan["plugin"],
        "protocol": plan["protocol"],
        "verify_values": {key: preset.values[key] for key in sorted(keys)},
    }


def case_by_id(plan: dict[str, Any], case_id: str) -> dict[str, Any]:
    matches = [case for case in plan["cases"] if case["id"] == case_id]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one planned case: {case_id}")
    case: dict[str, Any] = matches[0]
    return case


def run_case(plan_path: Path, case_id: str, output: Path) -> None:
    plan = checked_plan(plan_path)
    case = case_by_id(plan, case_id)
    preset = checked_state(plan_path, case)
    output = output_directory(output)
    request = worker_request(
        plan_path, plan, plan_path.parent / case["path"], preset, case["family"]
    )
    request["note"] = case["note"]
    result = invoke_worker(output, request, plan["protocol"]["per_case_timeout_seconds"])
    write_json(output / "result.json", {"plan_sha256": sha(plan_path), "case": case, **result})


def record_failure(plan_path: Path, case_id: str, output: Path, status: str) -> None:
    plan = checked_plan(plan_path)
    case = case_by_id(plan, case_id)
    output = output.resolve()
    if output.is_relative_to(Path("/Library/Arturia")):
        raise ValueError("Outputs must not be written into the Arturia installation")
    if not output.is_dir():
        output = output_directory(output)
    result = {
        "plan_sha256": sha(plan_path),
        "case": case,
        "status": status,
        "evidence": "outer_supervisor_exit_record",
    }
    with (output / "result.json").open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")


def metric_range(rows: list[dict[str, Any]], metric: str, repeats: int) -> dict[str, Any]:
    values = []
    for row in rows:
        measured = row.get("metrics", {}).get(metric, {})
        value = measured.get("value")
        if (
            row.get("status") == "ok"
            and measured.get("status") == "ok"
            and type(value) in (float, int)
            and math.isfinite(value)
        ):
            values.append(value)
    result = {
        "planned": repeats,
        "valid": len(values),
        "median": median(values) if values else None,
        "min": min(values) if values else None,
        "max": max(values) if values else None,
        "complete": len(rows) == repeats == len(values),
    }
    return result


def compare_ranges(baseline: dict[str, Any], variant: dict[str, Any]) -> str | None:
    if baseline["complete"] and variant["complete"]:
        if variant["min"] > baseline["max"]:
            return "higher"
        if variant["max"] < baseline["min"]:
            return "lower"
    return None


def comparisons(plan: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    index: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for row in rows:
        case = row["case"]
        index.setdefault((case["family"], case["state"], case["note"]), []).append(row)
    repeats = plan["protocol"]["repeats"]
    result = {}
    for family, config in plan["families"].items():
        states = {}
        for state, metric in METRICS.items():
            notes: dict[str, Any] = {}
            for note in config["notes"]:
                base = metric_range(index.get((family, "baseline", note), []), metric, repeats)
                variant = metric_range(index.get((family, state, note), []), metric, repeats)
                notes[str(note)] = {
                    "baseline": base,
                    "intervention": variant,
                    "direction": compare_ranges(base, variant),
                }
            directions = {entry["direction"] for entry in notes.values()}
            direction = next(iter(directions)) if len(notes) == 2 and len(directions) == 1 else None
            states[state] = {
                "metric": metric,
                "status": "supported_direction" if direction else "inconclusive",
                "direction": direction,
                "notes": notes,
            }
        result[family] = states
    return result


def summarize(plan_path: Path, plan: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_case: dict[str, dict[str, Any]] = {}
    plan_sha = sha(plan_path)
    for row in rows:
        case_id = row["case"]["id"]
        if (
            row["case"] != case_by_id(plan, case_id)
            or row["plan_sha256"] != plan_sha
            or row["status"] not in STATUSES
            or case_id in by_case
        ):
            raise ValueError(f"Invalid or duplicate case evidence: {case_id}")
        by_case[case_id] = row
    counts = dict.fromkeys(sorted(STATUSES | {"missing"}), 0)
    for case in plan["cases"]:
        observed = by_case.get(case["id"])
        counts[observed["status"] if observed else "missing"] += 1
    return {
        "format": "minifreak-lab.calibration.v1",
        "plan_sha256": plan_sha,
        "planned_cases": len(plan["cases"]),
        "observed_cases": len(rows),
        "status_counts": counts,
        "comparisons": comparisons(plan, rows),
        "results": rows,
        "missing_case_ids": [case["id"] for case in plan["cases"] if case["id"] not in by_case],
        "basis": "Descriptive ranges must be disjoint at both pitches; no significance claim",
    }


def aggregate(plan_path: Path, results: Path, output: Path) -> None:
    plan = checked_plan(plan_path)
    rows = []
    for case in plan["cases"]:
        path = results / case["id"] / "result.json"
        if path.is_file():
            rows.append({**read_json(path), "result_sha256": sha(path)})
    report = summarize(plan_path, plan, rows)
    if output.resolve().is_relative_to(Path("/Library/Arturia")):
        raise ValueError("Outputs must not be written into the Arturia installation")
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    plan.add_argument("--recipes", type=Path, default=PROJECT / "recipes")
    plan.add_argument("--out", type=Path, required=True)
    for command in ("run", "failure", "aggregate"):
        child = sub.add_parser(command)
        child.add_argument("--plan", type=Path, required=True)
        child.add_argument("--out", type=Path, required=True)
        if command == "aggregate":
            child.add_argument("--results", type=Path, required=True)
        else:
            child.add_argument("--case", required=True)
        if command == "failure":
            child.add_argument("--status", required=True, choices=("timeout", "plugin_error"))
    plugin = sub.add_parser("_worker")
    plugin.add_argument("request", type=Path)
    plugin.add_argument("result", type=Path)
    args = parser.parse_args()
    if args.command == "plan":
        print(freeze(args.library, args.recipes, args.out))
    elif args.command == "run":
        run_case(args.plan.resolve(), args.case, args.out)
    elif args.command == "failure":
        record_failure(args.plan.resolve(), args.case, args.out, args.status)
    elif args.command == "aggregate":
        aggregate(args.plan.resolve(), args.results, args.out)
    else:
        worker(args.request, args.result)


if __name__ == "__main__":
    main()
