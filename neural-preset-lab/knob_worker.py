"""Measure a representative control in each verified active preset block."""

from __future__ import annotations

import copy
import json
import math
import sys
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

import numpy as np
import soundfile as sf

import worker as base

FACTORY = Path("/Library/Audio/Presets/Neural DSP")
DESIGN = "P3"
HOLDOUTS = ("P1", "P5")
# Select continuous controls and leave mode selectors (even numeric ones) alone.
PREFERRED = (
    "gain", "drive", "compression", "threshold", "blend", "mix", "spread", "feedback",
    "position", "band5", "intensity", "sensitivity", "tone", "width", "decay", "speed",
    "volume", "outputlevel", "output", "miclevel", "master", "level", "treble", "bass",
)


def empirical_ranges(plugin: str) -> tuple[dict[base.Field, tuple[float, float]], int, int]:
    observations = defaultdict(set)
    rejected = 0
    verified = 0
    for path in (FACTORY / plugin).rglob("*.xml"):
        try:
            candidate = base.load(path, base.PRESET_TAGS[plugin])
            app_model = next(child for child in candidate.children if child.tag == "appModel")
            values = base.fields(base.preset_xml(app_model))
        except (ValueError, OSError, StopIteration):
            rejected += 1
            continue
        for field, value in values.items():
            try:
                number = float(value)
            except ValueError:
                continue
            if math.isfinite(number):
                observations[field].add(number)
        verified += 1
    bounds = {
        field: (min(numbers), max(numbers))
        for field, numbers in observations.items()
        if len(numbers) > 1
    }
    return bounds, verified, rejected


def control_priority(label: str, block_path: tuple[str, ...], field: base.Field, model: str) -> int:
    path, name = field
    lower = name.lower()
    if label == "gate":
        return 0 if name == "gateThreshold" and path == block_path else -1
    if label == "doubler":
        return 0 if name == "doublerSpread" and path == block_path else -1
    if label == "transpose":
        return 0 if name == "transpose" and path == block_path else -1
    if label == "eqCompressor":
        return 0 if name.endswith("CompressorInput") and path == block_path else -1
    if label == "eq" and "compressor" in lower:
        return -1
    if label in ("leftCab", "rightCab", "leftRoom", "rightRoom", "cab"):
        prefix = "leftCab" if label == "cab" else label
        names = (f"{prefix}Position", f"{prefix}MicLevel", f"{prefix}Pan")
        return names.index(name) if name in names and path == block_path else -1
    if label == "amp":
        if path[:len(block_path)] != block_path or path[-1] != f"{model}Amp":
            return -1
    elif label == "multivoicer":
        if path[:len(block_path)] != block_path or name not in ("multivoicerTone", "multivoicerWidth"):
            return -1
    elif path != block_path:
        return -1
    for priority, suffix in enumerate(PREFERRED):
        if lower.endswith(suffix):
            return priority
    return -1


def plan_control(
    label: str,
    ablation: dict[str, Any],
    state: dict[base.Field, str],
    bounds: dict[base.Field, tuple[float, float]],
    model: str,
) -> tuple[base.Field, float, tuple[float, float], dict[str, float]] | None:
    block_path = tuple(ablation["field"].split("/")[:-1])
    candidates = []
    for field, raw_value in state.items():
        priority = control_priority(label, block_path, field, model)
        if priority < 0 or field not in bounds:
            continue
        center = float(raw_value)
        low, high = bounds[field]
        width = high - low
        if not low <= center <= high:
            continue
        step = width * 0.2
        if label in ("transpose", "doubler"):
            step = max(round(step), 1)
        directions = {}
        for key, width_available, sign in (("lower", center - low, -1), ("upper", high - center, 1)):
            move = min(step, width_available)
            if move >= step / 4:
                directions[key] = center + sign * move
        if directions:
            candidates.append((len(directions), -priority, field, center, (low, high), directions))
    if not candidates:
        return None
    _, _, selected, center, domain, directions = max(candidates, key=lambda entry: entry[:2])
    return selected, center, domain, directions


def feature_changes(reference: dict[str, Any], changed: dict[str, Any]) -> dict[str, float]:
    keys = (
        "active_rms_dbfs", "active_crest_db", "high_low_ratio_db", "stereo_difference_db",
        "tail_first_second_relative_db",
    )
    return {
        key: changed[key] - reference[key]
        for key in keys
        if changed.get(key) is not None and reference.get(key) is not None
    }


def measured_difference(ablation: dict[str, Any], evidence: dict[str, Any]) -> bool:
    if ablation["status"] == "measured_weak":
        return True
    measured = ablation["relative_waveform_difference_db"]
    repeat = evidence["baseline_repeat"]
    changes = ablation["raw_delta"]
    if measured > max(-80, repeat["relative_waveform_difference_db"] + 3):
        return True
    comparison = ablation.get("metric_repeatability")
    if comparison is not None:
        return any(item["exceeds_observed_variation"] for item in comparison.values())
    repeat_delta = repeat["delta"]
    for key in (
        "other_minus_base_active_rms_db", "other_minus_base_crest_db",
        "other_minus_base_high_low_ratio_db",
    ):
        if abs(changes[key]) > abs(repeat_delta[key]) + base.REPEAT_MARGIN_DB:
            return True
    key = "other_minus_base_band_level_db"
    return any(
        abs(level) > abs(repeat_delta[key][band]) + base.REPEAT_MARGIN_DB
        for band, level in changes[key].items()
    )


def render_change(
    plugin: Any,
    envelope: dict[str, Any],
    original: Any,
    field: base.Field,
    target: float,
    plugin_name: str,
    position: str,
    dry: np.ndarray,
    baseline: dict[str, Any],
    stock_audio: np.ndarray,
    local_repeat: dict[str, Any],
) -> tuple[dict[str, Any], np.ndarray]:
    changed = copy.deepcopy(original)
    item = changed
    for tag in field[0][1:]:
        item = item.find(tag)
        if item is None:
            raise ValueError(f"Cannot locate active control {base.field_name(field)}")
    requested = format(target, ".6g")
    item.set(field[1], requested)
    expect = base.fields(changed)
    base.set_state(plugin, envelope, changed)
    _, readback = base.au_state(plugin.raw_state)
    readback_fields = base.fields(readback)
    observed = base.compare_state(expect, readback_fields, plugin_name)
    if observed["differences"]:
        raise ValueError(f"AU did not retain single control set: {observed['differences']}")
    wet, noise = base.render(plugin, dry)
    _, rendered_state = base.au_state(plugin.raw_state)
    after = base.compare_state(expect, base.fields(rendered_state), plugin_name)
    if after["differences"]:
        raise ValueError(f"AU control state changed while rendering {position}: {after['differences']}")
    measure = base.metrics(wet)
    reference = baseline["positions"][position]
    raw = reference["render"]
    baseline_repeat = reference["repeat"]
    changes = base.feature_changes(raw, measure)
    repeats = (baseline_repeat["feature_changes"], local_repeat["feature_changes"])
    waveform_difference = base.relative_waveform_difference(stock_audio, wet, raw["active_rms_dbfs"])
    waveform_repeat = max(
        baseline_repeat["relative_waveform_difference_db"],
        local_repeat["relative_waveform_difference_db"],
    )
    waveform_floor = max(-80, waveform_repeat + 3)
    record = {
        "position": position,
        "requested": target,
        "requested_state_value": requested,
        "readback": readback_fields[field],
        "pre_render_state_verification": observed,
        "post_render_state_verification": after,
        "status": "measured_weak" if base.signal_is_weak(measure, noise) else "measured",
        "render": measure,
        "preroll_rms_dbfs": noise,
        "raw_delta": base.delta(raw, measure),
        "metric_repeatability": base.repeat_comparison(changes, *repeats),
        "waveform_repeatability": {
            "relative_waveform_difference_db": waveform_difference,
            "observed_variation_db": waveform_repeat,
            "required_difference_db": waveform_floor,
            "exceeds_observed_variation": waveform_difference > waveform_floor,
        },
    }
    if record["status"] == "measured":
        record["feature_changes_db"] = feature_changes(raw, measure)
    else:
        recovery = base.check_restored_signal(plugin, envelope, original, dry, plugin_name)
        record["original_state_recovery"] = recovery
        if not recovery["passed"]:
            record.update(status="invalid", error="Original state did not recover a usable signal")
    return record, wet


def archived_controls(
    output: Path, job: dict[str, Any], baseline_hash: str, code: dict[str, str]
) -> list[dict[str, Any]]:
    """Recover completed directions from compatible, preserved evidence."""
    previous = output / "evidence.json"
    if previous.is_file():
        backup = output / f"resume-evidence-{base.hash_file(previous)}.json"
        if not backup.exists():
            temporary = backup.with_suffix(".tmp")
            temporary.write_bytes(previous.read_bytes())
            temporary.replace(backup)
    candidates = []
    compatible_worker_hashes = {
        code["knob_worker.py"],
        "868268ccb2b5c18eef4c25269973420cdba9682ed9b8b2bb83c4ceeee88221eb",
        "fad48d659219df91184c2c9e37d6bc06cf1174799f534d9bf403223ae3ad4f4b",
    }
    for record in sorted(output.glob("resume-evidence-*.json"),
                         key=lambda path: path.stat().st_mtime, reverse=True):
        try:
            saved = json.loads(record.read_text())
            saved_code = saved["code_sha256"]
            if (
                saved["job"] == job and saved["baseline_sha256"] == baseline_hash
                and saved_code["knob_worker.py"] in compatible_worker_hashes
                and all(saved_code[key] == code[key] for key in ("worker.py", "au_host.py"))
                and isinstance(saved["controls"], dict)
            ):
                candidates.append(saved["controls"])
        except (KeyError, OSError, TypeError, ValueError):
            continue
    return candidates


def recover_direction(
    archives: list[dict[str, Any]], output: Path, label: str,
    direction: str, entry: dict[str, Any], target: float,
) -> dict[str, Any] | None:
    for saved in archives:
        previous = saved.get(label, {})
        if not all(previous.get(key) == entry[key] for key in ("control", "stock_value", "factory_range")):
            continue
        result = previous.get("directions", {}).get(direction, {})
        if result.get("status") not in ("measured", "measured_weak"):
            continue
        if result.get("design", {}).get("requested") != target:
            continue
        holdouts = result.get("holdouts", {})
        if not all(
            holdouts.get(pos, {}).get("status") in ("measured", "measured_weak")
            and holdouts[pos].get("requested") == target for pos in HOLDOUTS
        ):
            continue
        if any(
            path is not None and (
                not (output / path).resolve().is_relative_to(output.resolve())
                or not (output / path).is_file()
            )
            for path in result.get("audio", {}).values()
        ):
            continue
        return result
    return None


def process(
    job: dict[str, Any], baseline_path: Path, output: Path, evidence: dict[str, Any],
    archives: list[dict[str, Any]],
) -> None:
    evidence["stage"] = "baseline_check"
    baseline = json.loads(baseline_path.read_text())
    plugin_name = job["plugin"]
    baseline_status = baseline["status"]
    evidence.update(
        baseline=str(baseline_path.resolve()),
        baseline_sha256=base.hash_file(baseline_path),
        baseline_status=baseline_status,
        baseline_ablation_status=baseline.get("ablation_status"),
        baseline_error=baseline.get("error"),
    )
    if baseline["job"] != job or baseline_status not in ("complete", "partial"):
        raise ValueError("Knob measurements require matching complete or partial baseline evidence")
    if baseline_status == "partial" and any(
        baseline["positions"].get(position, {}).get("status") != "complete"
        for position in base.DI_NAMES
    ):
        raise ValueError("Partial baseline must contain five valid pickup-position renders")
    if base.hash_file(Path(job["preset"])) != baseline["preset_sha256"]:
        raise ValueError("Preset changed since the baseline")
    original = base.ET.fromstring((baseline_path.parent / baseline["chain_xml"]).read_bytes())
    state = base.fields(original)
    component = base.COMPONENTS / f"{plugin_name}.component"
    version = base.plistlib.loads((component / "Contents" / "Info.plist").read_bytes()).get(
        "CFBundleShortVersionString"
    )
    if baseline["component_version"] != version:
        raise ValueError("AU version changed since the baseline")
    model = baseline["chain"]["selected_amp_model"]
    bounds, scanned, rejected = empirical_ranges(plugin_name)
    evidence["control_range"] = {
        "method": "Observed range across readable installed factory presets",
        "factory_presets_read": scanned,
        "factory_presets_rejected": rejected,
    }
    if not scanned:
        raise ValueError("No reference factory preset control values")
    plans = {
        label: plan_control(label, ablation, state, bounds, model)
        for label, ablation in baseline["ablations"].items()
        if label != "cab" and ablation["status"] in ("measured", "measured_weak")
    }
    if baseline_status == "partial" and not any(plans.values()):
        raise ValueError("Partial baseline has no verified block with a usable control range")

    evidence["stage"] = "load_di_and_au"
    dry = {}
    stock_audio = {}
    for position in (DESIGN, *HOLDOUTS):
        previous = baseline["positions"][position]
        path = Path(previous["di_path"])
        if base.hash_file(path) != previous["di_sha256"]:
            raise ValueError(f"DI changed since the baseline: {position}")
        di, rate = sf.read(path, dtype="float32", always_2d=True)
        if rate != base.RATE or di.shape[1] != 1 or not np.isfinite(di).all():
            raise ValueError(f"Invalid DI: {position}")
        dry[position] = di.T
        raw_path = baseline_path.parent / previous["audio"]["raw"]
        wet, rate = sf.read(raw_path, dtype="float32", always_2d=True)
        if rate != base.RATE or wet.shape != (di.shape[0] + base.POSTROLL, 2):
            raise ValueError(f"Baseline audio layout differs from evidence: {position}")
        if not np.isfinite(wet).all():
            raise ValueError(f"Baseline audio is not finite: {position}")
        stock_audio[position] = wet.T

    base.write_evidence(output, evidence)
    plugin = base.au_host.load_plugin(str(component))
    envelope, _ = base.au_state(plugin.raw_state)
    current, initialization = base.prime(plugin, envelope, original, plugin_name)
    evidence["host_initialization"] = initialization
    state_check = base.compare_state(state, base.fields(current), plugin_name)
    if state_check["differences"]:
        raise ValueError(f"Baseline state could not be restored: {state_check['differences']}")

    evidence["state_verification"] = state_check
    repeats = {}
    evidence["stock_repeats_in_knob_host"] = repeats
    for position, audio in stock_audio.items():
        repeat = base.measure_repeat(
            plugin, envelope, original, plugin_name, dry[position], audio,
            baseline["positions"][position]["render"],
        )
        repeats[position] = repeat
        if repeat["status"] != "measured":
            raise ValueError(f"Knob AU did not recover a usable verified baseline: {position}")
    (output / "audio").mkdir(exist_ok=True)
    evidence["stage"] = "control_experiments"
    evidence["resumed_directions"] = []
    for label, ablation in baseline["ablations"].items():
        entry: dict[str, Any] = {}
        evidence["controls"][label] = entry
        if ablation["status"] not in ("measured", "measured_weak"):
            entry.update(
                status="excluded",
                reason="Baseline block change is unverified.",
                baseline_ablation_status=ablation["status"],
                baseline_ablation_error=ablation.get("error"),
            )
            continue
        if label == "cab":
            entry.update(
                status="not_applicable",
                reason="Cabinet controls are measured on individual active mic or room paths.",
            )
            continue
        control = plans.get(label)
        if control is None:
            entry.update(
                status="not_applicable",
                reason="No continuous control has a usable observed factory-preset range.",
            )
            continue
        field, center, domain, directions = control
        entry.update(
            status="running",
            bypass_change_exceeded_variation=measured_difference(ablation, baseline),
            control=base.field_name(field),
            stock_value=center,
            factory_range=list(domain),
            directions={},
            unavailable_directions=sorted({"lower", "upper"} - directions.keys()),
        )
        for direction, target in directions.items():
            saved = recover_direction(archives, output, label, direction, entry, target)
            if saved is not None:
                entry["directions"][direction] = saved
                evidence["resumed_directions"].append(f"{label}:{direction}")
                base.write_evidence(output, evidence)
                continue
            evidence["stage"] = f"control_{label}_{direction}"
            result: dict[str, Any] = {"holdouts": {}}
            entry["directions"][direction] = result
            try:
                design, render = render_change(
                    plugin, envelope, original, field, target, plugin_name, DESIGN,
                    dry[DESIGN], baseline, stock_audio[DESIGN], repeats[DESIGN],
                )
                result["design"] = design
                if design["status"] == "invalid":
                    raise ValueError(design["error"])
                if design["status"] == "measured":
                    reference, changed, gains = base.matched(stock_audio[DESIGN], render)
                    stem = f"audio/{label}-{direction}"
                    first_path = output / f"{stem}-stock.flac"
                    second_path = output / f"{stem}-changed.flac"
                    excerpt = base.save_matched_excerpt(
                        first_path, second_path, stock_audio[DESIGN], render
                    )
                    result.update(
                        audio={
                            "stock": f"{stem}-stock.flac" if excerpt["status"] == "verified" else None,
                            "changed": (
                                f"{stem}-changed.flac" if excerpt["status"] == "verified" else None
                            ),
                        },
                        saved_comparison=excerpt,
                        gain_match=gains,
                        gain_matched_delta=base.delta(base.metrics(reference), base.metrics(changed)),
                    )
                prediction = design.get("feature_changes_db")
                result["predicted_holdout_feature_changes_db"] = prediction
                base.write_evidence(output, evidence)
                for position in HOLDOUTS:
                    measured, _ = render_change(
                        plugin, envelope, original, field, target, plugin_name, position,
                        dry[position], baseline, stock_audio[position], repeats[position],
                    )
                    observed = measured.get("feature_changes_db")
                    if prediction is not None and observed is not None:
                        measured["actual_minus_prediction_db"] = {
                            key: observed[key] - value for key, value in prediction.items()
                            if key in observed
                        }
                        measured["direction_vs_prediction"] = base.compare_directions(
                            {key: design["metric_repeatability"][key] for key in prediction},
                            measured["metric_repeatability"],
                        )
                    result["holdouts"][position] = measured
                    if measured["status"] == "invalid":
                        raise ValueError(measured["error"])
                result["status"] = "measured" if prediction is not None else "measured_weak"
            except (ValueError, OSError, RuntimeError) as exc:
                result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            base.write_evidence(output, evidence)
        entry["status"] = (
            "partial" if any(v["status"] == "failed" for v in entry["directions"].values())
            else "measured"
        )
    evidence["summary"] = {
        status: sum(entry["status"] == status for entry in evidence["controls"].values())
        for status in ("measured", "not_applicable", "excluded", "partial")
    }
    incomplete = []
    if baseline_status == "partial":
        incomplete.append(f"Baseline incomplete: {baseline.get('error') or 'partial ablation'}")
    if evidence["summary"]["partial"]:
        incomplete.append("One or more control changes failed")
    if incomplete:
        evidence["status"] = "partial"
        evidence["stage"] = "study_partial"
        evidence["error"] = ". ".join(incomplete)
    else:
        evidence["status"] = "complete"
        evidence["stage"] = "complete"


def main() -> int:
    if len(sys.argv) != 4:
        print("Usage: knob_worker.py JOB_JSON BASE_EVIDENCE OUTPUT_DIR", file=sys.stderr)
        return 2
    job_path, baseline_path, output = map(Path, sys.argv[1:])
    output.mkdir(parents=True, exist_ok=True)
    evidence: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "stage": "job_load",
        "measurement_scope": "Offline machine measurements; no listening or hardware verification.",
        "code_sha256": base.code_hashes(),
        "prediction": "Use P3 control-induced changes unchanged for P1/P5, before their renders.",
        "censored_metrics": "Omit tail and stereo changes or errors if either side is censored.",
        "comparison_excerpt_seconds": [base.COMPARE_START / base.RATE, base.COMPARE_STOP / base.RATE],
        "controls": {},
    }
    try:
        job = json.loads(job_path.read_text())
        archives = archived_controls(output, job, base.hash_file(baseline_path), evidence["code_sha256"])
        evidence["job"] = job
        process(job, baseline_path, output, evidence, archives)
    except Exception as exc:
        evidence.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
    base.write_evidence(output, evidence)
    print(f"{evidence['status']}: {output / 'evidence.json'}", flush=True)
    return 0 if evidence["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
