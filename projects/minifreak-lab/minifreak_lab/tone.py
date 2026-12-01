"""Generate and remeasure a MiniFreak draft from supported tone requirements."""

import argparse
import json
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .__main__ import output_directory, write_json
from .exchange import document, load_document, reconstruct, write_mnfx
from .experiments import (
    checked_plan,
    checked_state,
    compare_ranges,
    invoke_worker,
    metric_range,
    read_json,
    sha,
    summarize,
    worker_request,
)
from .intent import parse
from .presets import Preset, digest, read_preset

AXES = {
    "brightness": ("cutoff_low", "cutoff_high"),
    "onset": ("attack_low", "attack_high"),
    "release": ("release_low", "release_high"),
    "effect_tail": ("reverb_on",),
}


def verified_calibration(plan_path: Path, plan: dict[str, Any], path: Path) -> dict[str, Any]:
    report = read_json(path)
    if report["plan_sha256"] != sha(plan_path):
        raise ValueError("Calibration plan hash mismatch")
    for row in report["results"]:
        original = {key: value for key, value in row.items() if key != "result_sha256"}
        data = json.dumps(original, ensure_ascii=False, indent=2) + "\n"
        if digest(data.encode()) != row["result_sha256"]:
            raise ValueError(f"Calibration result hash mismatch: {row['case']['id']}")
    if report != summarize(plan_path, plan, report["results"]):
        raise ValueError("Calibration summary does not match its individual case evidence")
    return report


def select(
    intent: dict[str, Any], plan: dict[str, Any], calibration: dict[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    family = intent["family"]
    selected: dict[str, Any] = {}
    missing = []
    for axis, direction in intent["axes"].items():
        for state in AXES[axis]:
            comparison = calibration["comparisons"][family][state]
            if (
                comparison["status"] == "supported_direction"
                and comparison["direction"] == direction
            ):
                selected[axis] = {
                    "state": state,
                    "changes": plan["states"][family][state]["changes_from_baseline"],
                    **comparison,
                }
                break
        else:
            missing.append(axis)
    return selected, missing


def assess(
    selected: dict[str, Any], rows: dict[int, list[dict[str, Any]]], repeats: int
) -> dict[str, Any]:
    assessment = {}
    for axis, selection in selected.items():
        checks = {}
        for note, candidates in rows.items():
            baseline = selection["notes"][str(note)]["baseline"]
            candidate = metric_range(candidates, selection["metric"], repeats)
            direction = compare_ranges(baseline, candidate)
            checks[str(note)] = {
                "baseline": baseline,
                "candidate": candidate,
                "direction": direction,
                "passed": direction == selection["direction"],
            }
        assessment[axis] = {
            "metric": selection["metric"],
            "required_direction": selection["direction"],
            "passed": len(checks) == 2 and all(note["passed"] for note in checks.values()),
            "notes": checks,
        }
    return assessment


def _round_trip(
    staging: Path,
    candidate: Preset,
    baseline: Preset,
    definitions_path: Path,
    metadata: dict[str, Any],
) -> None:
    (staging / "template.native").write_bytes(baseline.data)
    shutil.copyfile(definitions_path, staging / "parameters.json")
    definitions = read_json(definitions_path)
    doc = document(
        candidate,
        definitions,
        "template.native",
        "parameters.json",
        sha(definitions_path),
        metadata,
    )
    doc["source"]["sha256"] = digest(baseline.data)
    preset_path = staging / "preset.json"
    write_json(preset_path, doc)
    reconstructed = reconstruct(*load_document(preset_path))
    if reconstructed.data != candidate.data:
        raise ValueError("Editable JSON does not reconstruct the measured tone byte for byte")
    write_mnfx(staging / "preset.mnfx", reconstructed)


def generate(plan_path: Path, calibration_path: Path, prompt: str, destination: Path) -> str:
    plan_path = plan_path.resolve()
    plan = checked_plan(plan_path)
    intent = parse(prompt, plan_path.parent / "inputs/tone-vocabulary.json")
    destination = output_directory(destination)
    write_json(destination / "intent.json", intent)
    report: dict[str, Any] = {
        "format": "minifreak-lab.tone.v1",
        "family": intent["family"],
        "plan_sha256": sha(plan_path),
        "intent_sha256": sha(destination / "intent.json"),
        "listening_status": "not_reviewed",
        "standalone_import_status": "not_checked",
        "hardware_status": "not_checked",
    }

    def finish(status: str, **details: Any) -> str:
        write_json(destination / "manifest.json", {**report, **details, "status": status})
        return status

    if intent["status"] != "parsed":
        return finish(intent["status"], reason="No supported, unambiguous measured intent")
    try:
        calibration = verified_calibration(plan_path, plan, calibration_path)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return finish("invalid_evidence", reason=str(exc))
    report["calibration_sha256"] = sha(calibration_path)
    if calibration["observed_cases"] != calibration["planned_cases"]:
        return finish(
            "unsupported_measurement", reason="Calibration case denominator is incomplete"
        )

    selected, unsupported = select(intent, plan, calibration)
    report["selected_interventions"] = selected
    if unsupported:
        return finish(
            "unsupported_measurement",
            unsupported_axes=unsupported,
            reason="No same-direction evidence at both pitches for these constraints",
        )

    family = intent["family"]
    base_state = plan["states"][family]["baseline"]
    baseline = checked_state(plan_path, base_state)
    changes = {
        key: value for selection in selected.values() for key, value in selection["changes"].items()
    }
    candidate = baseline.change(changes, f"Lab {family.title()} {report['intent_sha256'][:8]}")
    report.update(
        {
            "source": {
                "default_sha256": plan["frozen_inputs"]["Default.native"]["sha256"],
                "baseline_sha256": digest(baseline.data),
                "recipe": plan["frozen_inputs"][f"{family}.recipe.json"],
                "plugin": plan["plugin"],
            },
            "changed_settings": {
                key: {"baseline": baseline.values[key], "candidate": candidate.values[key]}
                for key in changes
            },
            "candidate_sha256": digest(candidate.data),
            "limits": [
                "Relative to one frozen dry baseline per family, at two notes and one velocity",
                "Each interval is min/max of three loads, not a confidence interval",
                "Final combined candidate was measured independently; axes can interact",
                "Brightness uses spectral centroid; onset speed uses the 10-90% RMS rise",
            ],
        }
    )
    protocol = plan["protocol"]
    repeats = protocol["repeats"]
    timeout = protocol["per_case_timeout_seconds"]
    logs = destination / "logs"
    logs.mkdir()
    with TemporaryDirectory(prefix=".candidate-", dir=destination) as temporary:
        staging = Path(temporary)
        native_path = staging / "candidate.native"
        native_path.write_bytes(candidate.data)
        request = worker_request(plan_path, plan, native_path, candidate, family)
        rows: dict[int, list[dict[str, Any]]] = {}
        notes = plan["families"][family]["notes"]
        for note in notes:
            rows[note] = []
            for repeat in range(1, repeats + 1):
                label = f"note-{note}-repeat-{repeat}"
                render_dir = staging / label
                render_dir.mkdir()
                preview = (
                    {"preview": str(staging / "preview.wav")}
                    if (note == notes[0] and repeat == 1)
                    else {}
                )
                result = invoke_worker(render_dir, {**request, "note": note, **preview}, timeout)
                shutil.copyfile(render_dir / "worker.log", logs / f"{label}.log")
                rows[note].append({"note": note, "repeat": repeat, **result})
        report["renders"] = rows
        report["final_checks"] = assess(selected, rows, repeats)
        if not all(item["passed"] for item in report["final_checks"].values()):
            return finish(
                "unsupported_measurement",
                reason="The combined candidate did not satisfy all requested constraints",
            )
        try:
            definitions_path = plan_path.parent / "inputs/parameters.json"
            _round_trip(
                staging,
                candidate,
                baseline,
                definitions_path,
                {
                    "tone_intent_sha256": report["intent_sha256"],
                    "calibration_sha256": report["calibration_sha256"],
                    "baseline_sha256": digest(baseline.data),
                    "verified_relative_constraints": intent["axes"],
                },
            )
            export = staging / "archive-reload"
            export.mkdir()
            reloaded = invoke_worker(
                export,
                {
                    **request,
                    "mnfx": str(staging / "preset.mnfx"),
                    "vstpreset": str(staging / "preset.vstpreset"),
                },
                timeout,
            )
            shutil.copyfile(export / "worker.log", logs / "archive-reload.log")
            report["archive_reload"] = reloaded
            if reloaded["status"] != "ok":
                return finish("export_failed", reason="Fresh plugin rejected the archive payload")
            vst_file = staging / "preset.vstpreset"
            preview_file = staging / "preview.wav"
            actual = read_preset(vst_file)
            if (
                actual.name != candidate.name
                or sha(vst_file) != reloaded["vstpreset_sha256"]
                or sha(preview_file) != rows[notes[0]][0]["preview_sha256"]
                or any(
                    not math.isclose(actual.values[key], value, abs_tol=0.0002)
                    for key, value in request["verify_values"].items()
                )
            ):
                return finish(
                    "export_failed", reason="Rendered or exported artifacts did not verify"
                )
            artifacts: dict[str, str] = {}
            for name in (
                "preset.json",
                "template.native",
                "parameters.json",
                "preset.mnfx",
                "preset.vstpreset",
                "preview.wav",
            ):
                path = staging / name
                artifacts[name] = sha(path)
            for name in artifacts:
                (staging / name).replace(destination / name)
        except (OSError, ValueError, KeyError) as exc:
            return finish("export_failed", reason=str(exc))
        return finish(
            "generated",
            artifacts=artifacts,
            preview_note=notes[0],
            explanation=(
                "The combined draft met every listed relative constraint at both frozen pitches."
            ),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generation = commands.add_parser("generate")
    generation.add_argument("--plan", type=Path, required=True)
    generation.add_argument("--calibration", type=Path, required=True)
    generation.add_argument("--prompt", required=True)
    generation.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(generate(args.plan, args.calibration, args.prompt, args.out))


if __name__ == "__main__":
    main()
