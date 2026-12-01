"""Render and measure one installed Neural DSP guitar preset in an isolated process."""

from __future__ import annotations

import copy
import json
import math
import plistlib
import struct
import sys
import traceback
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np
import soundfile as sf
from scipy.signal import welch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import au_host  # noqa: E402
import tone_common  # noqa: E402
from neural_preset import Node, load  # noqa: E402

hash_file = tone_common.file_sha256

COMPONENTS = Path("/Library/Audio/Plug-Ins/Components")
DI_ROOT = Path.home() / "Music" / "Logic" / "Miyavi Tele DI - Reamp WAV"
PRESET_TAGS = {
    "Archetype Cory Wong X": "cory-x",
    "Archetype Tim Henson X": "henson-x",
    "Archetype Nolly X": "nolly-x",
    "Archetype John Mayer X": "mayer",
}
AMP_MODELS = {
    "Archetype Cory Wong X": ("funk", "clean", "snob"),
    "Archetype Tim Henson X": ("acoustic", "rhythm", "lead"),
    "Archetype Nolly X": ("clean", "crunch", "rhythm", "lead"),
    "Archetype John Mayer X": ("vibroverb", "twoRock", "dumble", "threeInOne"),
}
DI_NAMES = {
    "P1": "P1 - STL-1 Bridge.wav",
    "P2": "P2 - Position 2.wav",
    "P3": "P3 - Stock Middle.wav",
    "P4": "P4 - Position 4.wav",
    "P5": "P5 - True Velvet Neck.wav",
}
RATE = 48000
PREROLL = RATE // 2
POSTROLL = 4 * RATE
BUFFER_SIZE = 256
PRIME_FRAMES = 4800
PRIME_SETTLE_SECONDS = 0.45
CLIP_RMS_TOLERANCE_DB = 0.01
REPEAT_MARGIN_DB = 0.1
MATCH_TARGET = -24.0
MATCH_PEAK = -1.0
MIN_RMS = -80.0
MIN_PEAK = -65.0
FLOOR_DB = -180.0
ACTIVE_END = 20 * RATE
COMPARE_START = 7 * RATE
COMPARE_STOP = 15 * RATE
BANDS = (65, 180, 400, 900, 2000, 4000, 8000, 16000)
DESIGN_POSITIONS = ("P1", "P3", "P5")
HOLDOUT_NEIGHBORS = {"P2": ("P1", "P3"), "P4": ("P3", "P5")}
Field = tuple[tuple[str, ...], str]


def code_hashes() -> dict[str, str]:
    directory = Path(__file__).resolve().parent
    hashes = {
        name: hash_file(directory / name)
        for name in ("worker.py", "knob_worker.py", "au_host.py")
    }
    hashes["tone_common.py"] = hash_file(Path(tone_common.__file__))
    return hashes


def write_evidence(output: Path, evidence: dict[str, Any]) -> None:
    staging = output / ".evidence.tmp"
    staging.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    staging.replace(output / "evidence.json")


def au_state(raw: bytes) -> tuple[dict[str, Any], ET.Element]:
    envelope = plistlib.loads(raw)
    state = envelope["jucePluginState"]
    if state[:4] != b"VC2!" or len(state) < 8:
        raise ValueError("AU did not return a supported JUCE state")
    size = struct.unpack_from("<I", state, 4)[0]
    if size > len(state) - 8 or state[8 + size :].strip(b"\0"):
        raise ValueError("AU state XML length does not match its header")
    return envelope, ET.fromstring(state[8 : 8 + size].rstrip(b"\0"))


def preset_xml(node: Node) -> ET.Element:
    element = ET.Element(node.tag)
    for name, value in node.attrs.items():
        if value[:1] != b"\x05" or value[-1:] != b"\0":
            raise ValueError(f"Unsupported preset value: {node.tag}/{name}")
        element.set(name, value[1:-1].decode())
    for child in node.children:
        element.append(preset_xml(child))
    return element


def preset_model(path: Path, plugin_name: str, *, model_error: str) -> ET.Element:
    root = load(path, PRESET_TAGS[plugin_name])
    models = [node for node in root.children if node.tag == "appModel"]
    if len(models) != 1:
        raise ValueError(model_error)
    return preset_xml(models[0])


def merge_state(target: ET.Element, source: ET.Element) -> None:
    if target.tag != source.tag:
        raise ValueError(f"Preset and AU XML tags differ: {source.tag} / {target.tag}")
    target.attrib.update(source.attrib)
    for value in source:
        matches = target.findall(value.tag)
        if len(matches) > 1:
            raise ValueError(f"Ambiguous AU state node: {value.tag}")
        if matches:
            merge_state(matches[0], value)
        else:
            target.append(copy.deepcopy(value))


def fields(element: ET.Element, parent: tuple[str, ...] = ()) -> dict[Field, str]:
    path = (*parent, element.tag)
    result = {(path, name): value for name, value in element.attrib.items()}
    tags = [child.tag for child in element]
    if len(tags) != len(set(tags)):
        raise ValueError(f"Ambiguous state children: {'/'.join(path)}")
    for child in element:
        result.update(fields(child, path))
    return result


def field_name(field: Field) -> str:
    return "/".join((*field[0], f"@{field[1]}"))


def changed_state(
    original: ET.Element, field: Field, value: str, *, missing_message: str
) -> ET.Element:
    changed = copy.deepcopy(original)
    node = changed
    for tag in field[0][1:]:
        node = node.find(tag)
        if node is None:
            raise ValueError(missing_message)
    node.set(field[1], value)
    return changed


def encode_juce_state(element: ET.Element) -> bytes:
    xml = ET.tostring(element, encoding="utf-8")
    return b"VC2!" + struct.pack("<I", len(xml)) + xml + b"\0"


def set_state(plugin: Any, envelope: dict[str, Any], element: ET.Element) -> None:
    plugin.raw_state = plistlib.dumps(
        {**envelope, "jucePluginState": encode_juce_state(element)}, fmt=plistlib.FMT_BINARY
    )


def readback_fields(plugin: Any) -> dict[Field, str]:
    _, state = au_state(plugin.raw_state)
    return fields(state)


def compare_state(
    expected: dict[Field, str], actual: dict[Field, str], plugin_name: str,
    *, compare_factory_state: bool = False,
) -> dict[str, Any]:
    differences = []
    known_omissions = []
    runtime_metadata_changes = []
    for field, value in expected.items():
        observed = actual.get(field)
        if observed == value:
            continue
        if observed is not None:
            try:
                if math.isclose(float(value), float(observed), rel_tol=1e-6, abs_tol=1e-7):
                    continue
            except ValueError:
                pass
        item = {"field": field_name(field), "requested": value, "readback": observed}
        if (
            plugin_name == "Archetype Tim Henson X"
            and field[0][-1] == "multivoicer"
            and field[1] == "multivoicerVoicingID"
            and value == "-1"
            and observed is None
        ):
            known_omissions.append(item)
        elif (
            not compare_factory_state
            and field == (("appModel", "subModels", "preset"), "presetChanged")
            and value in ("false", "true")
            and observed in ("false", "true")
        ):
            runtime_metadata_changes.append(item)
        else:
            differences.append(item)
    return {
        "expected_fields": len(expected),
        "matched_fields": (
            len(expected) - len(differences) - len(known_omissions) - len(runtime_metadata_changes)
        ),
        "known_omissions": known_omissions,
        "runtime_metadata_changes": runtime_metadata_changes,
        "differences": differences,
    }


def db(amplitude: float) -> float:
    return float(20 * math.log10(max(amplitude, 10 ** (FLOOR_DB / 20))))


def rms(audio: np.ndarray) -> float:
    return math.sqrt(float(np.mean(np.square(audio, dtype=np.float64))))


def observed_difference(first: float, second: float) -> float | None:
    if first <= FLOOR_DB or second <= FLOOR_DB:
        return None
    return first - second


def metrics(audio: np.ndarray, active_end: int = ACTIVE_END) -> dict[str, Any]:
    phrase = audio[:, :active_end]
    phrase_rms = rms(phrase)
    phrase_peak = float(np.max(np.abs(phrase)))
    peak = float(np.max(np.abs(audio)))
    f, density = welch(phrase, fs=RATE, nperseg=4096, axis=1)
    power = density.mean(axis=0)
    bands = {}
    for low, high in zip(BANDS, BANDS[1:]):
        band_power = np.sum(power[(f >= low) & (f < high)]) * (f[1] - f[0])
        bands[f"{low}-{high}"] = db(math.sqrt(float(band_power)))
    tail = audio[:, -POSTROLL:] if audio.shape[1] > active_end + POSTROLL else None
    tail_rms = [db(rms(chunk)) for chunk in np.split(tail, 4, axis=1)] if tail is not None else []
    measure: dict[str, Any] = {
        "peak_dbfs": db(peak),
        "active_peak_dbfs": db(phrase_peak),
        "active_rms_dbfs": db(phrase_rms),
        "active_crest_db": db(phrase_peak) - db(phrase_rms),
        "active_band_rms_dbfs": bands,
        "high_low_ratio_db": bands["2000-4000"] - bands["180-400"],
        "samples_at_or_above_full_scale": int(np.count_nonzero(np.abs(audio) >= 1)),
        "tail_1s_rms_dbfs": tail_rms,
        "tail_first_second_relative_db": (
            observed_difference(tail_rms[0], db(phrase_rms)) if tail_rms else None
        ),
        "channel_rms_dbfs": [db(rms(channel)) for channel in phrase],
    }
    if audio.shape[0] == 2:
        left, right = phrase
        product = rms(left) * rms(right)
        stereo_difference = db(rms((left - right) / 2))
        measure.update(
            stereo_difference_db=observed_difference(stereo_difference, db(phrase_rms)),
            stereo_difference_rms_dbfs=stereo_difference,
            stereo_correlation=(
                float(np.clip(np.mean(left.astype(np.float64) * right) / product, -1, 1))
                if product > 0
                else None
            ),
        )
    return measure


def render(plugin: Any, dry: np.ndarray) -> tuple[np.ndarray, float]:
    source = np.pad(dry, ((0, 0), (PREROLL, POSTROLL)))
    stereo_source = np.repeat(source, 2, axis=0)
    stereo = plugin.process(stereo_source, RATE, buffer_size=BUFFER_SIZE, reset=True)
    if stereo.shape != stereo_source.shape:
        raise ValueError(f"Unexpected AU output size: {stereo.shape}, expected {stereo_source.shape}")
    if not np.isfinite(stereo).all():
        raise ValueError("AU output contains non-finite samples")
    return stereo[:, PREROLL:], db(rms(stereo[:, PREROLL // 2 : PREROLL]))


def prime(plugin: Any, envelope: dict[str, Any], original: ET.Element,
          plugin_name: str) -> tuple[ET.Element, dict[str, Any]]:
    set_state(plugin, envelope, original)
    expected = fields(original)
    _, initial = au_state(plugin.raw_state)
    initial_check = compare_state(expected, fields(initial), plugin_name)
    if getattr(plugin, "native_manages_initialization", False):
        return initial, {
            "sequence": ["load_native_au", "apply_original_state", "read_back_original_state"],
            "native_host_manages_initialization": True,
            "native_host": getattr(plugin, "initialization_evidence", None),
            "reapplied_state_verification": initial_check,
        }
    if plugin_name == "Archetype Tim Henson X":
        return initial, {
            "sequence": ["load_au", "apply_original_state", "read_back_original_state"],
            "prime_skipped_reason": "The Henson AU requires its native initialization backend.",
            "reapplied_state_verification": initial_check,
        }
    silence = np.zeros((2, PRIME_FRAMES), dtype=np.float32)
    primed = plugin.process(silence, RATE, buffer_size=BUFFER_SIZE, reset=True)
    if primed.shape != silence.shape or not np.isfinite(primed).all():
        raise ValueError("Unexpected AU output during initialization")
    au_host.service_events(PRIME_SETTLE_SECONDS)
    set_state(plugin, envelope, original)
    _, applied = au_state(plugin.raw_state)
    return applied, {
        "sequence": [
            "load_au", "initial_run_loop", "apply_original_state", "process_stereo_silence",
            "post_process_run_loop", "reapply_original_state", "read_back_original_state",
        ],
        "initial_run_loop_seconds": getattr(au_host, "INITIAL_SETTLE_SECONDS", 2.0),
        "silent_frames": PRIME_FRAMES,
        "silent_channels": 2,
        "sample_rate": RATE,
        "buffer_size": BUFFER_SIZE,
        "reset": True,
        "post_process_run_loop_seconds": PRIME_SETTLE_SECONDS,
        "first_state_verification": initial_check,
        "reapplied_state_verification": compare_state(expected, fields(applied), plugin_name),
    }


def matched(
    first: np.ndarray, second: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Apply one joint target so both signals can fit under the same peak ceiling."""
    rms_levels = [db(rms(array[:, :ACTIVE_END])) for array in (first, second)]
    crest_values = [
        db(float(np.max(np.abs(array)))) - level
        for array, level in zip((first, second), rms_levels)
    ]
    target = min(MATCH_TARGET, MATCH_PEAK - max(crest_values))
    gain_first, gain_second = (target - level for level in rms_levels)
    return (
        first * 10 ** (gain_first / 20),
        second * 10 ** (gain_second / 20),
        {"target_dbfs": target, "first_gain_db": gain_first, "second_gain_db": gain_second},
    )


def signal_is_weak(measure: dict[str, Any], preroll_dbfs: float) -> bool:
    return (
        measure["active_rms_dbfs"] < MIN_RMS
        or measure["active_peak_dbfs"] < MIN_PEAK
        or measure["active_rms_dbfs"] < preroll_dbfs + 3
    )


def check_restored_signal(
    plugin: Any,
    envelope: dict[str, Any],
    original: ET.Element,
    dry: np.ndarray,
    plugin_name: str,
) -> dict[str, Any]:
    set_state(plugin, envelope, original)
    expected = fields(original)
    initial_check = compare_state(expected, readback_fields(plugin), plugin_name)
    recovered, preroll = render(plugin, dry)
    final_check = compare_state(expected, readback_fields(plugin), plugin_name)
    observed = metrics(recovered)
    return {
        "passed": not (
            initial_check["differences"]
            or final_check["differences"]
            or signal_is_weak(observed, preroll)
        ),
        "pre_render_state_verification": initial_check,
        "post_render_state_verification": final_check,
        "render": observed,
        "preroll_rms_dbfs": preroll,
    }


def select_blocks(source: ET.Element, plugin_name: str) -> list[tuple[str, Field, str]]:
    values = fields(source)
    model_index = int(source.attrib["selectedAmp"])
    models = AMP_MODELS[plugin_name]
    if not 0 <= model_index < len(models):
        raise ValueError(f"Unsupported amp selection: {model_index}")
    eq_owner = f"{models[model_index]}EQ"
    blocks = []
    for field, value in values.items():
        path, name = field
        section = next((tag for tag in path if tag.endswith("Parameters")), None)
        owner = path[-1]
        label = None
        replacement = "false"
        if owner == "parameters":
            if name in ("gateActive", "doublerActive") and value == "true":
                label = name.removesuffix("Active")
            if name == "transpose" and float(value):
                label, replacement = "transpose", "0"
        if name == "sectionActive" and value == "true" and owner in (
            "ampParameters",
            "cabParameters",
            "wahParameters",
            "multivoicerParameters",
        ):
            if owner != "cabParameters" or values.get((path, "sectionActiveInternal")) != "false":
                label = owner.removesuffix("Parameters")
        if section == "eqParameters" and owner == eq_owner and value == "true":
            section_path = path[: path.index(section) + 1]
            if values.get((section_path, "sectionActive")) == "true":
                if name.endswith("EQActive"):
                    label = "eq"
                if name.endswith("CompressorActive"):
                    label = "eqCompressor"
        if (
            section in ("preFXParameters", "postFXParameters", "verbTremParameters")
            and name.endswith("Active")
            and name != "sectionActive"
            and value == "true"
        ):
            section_path = path[: path.index(section) + 1]
            if values.get((section_path, "sectionActive")) == "true":
                label = owner
        if (
            owner == "cabParameters"
            and values.get((path, "sectionActive")) == "true"
            and values.get((path, "sectionActiveInternal")) != "false"
            and name in ("leftRoomActive", "rightRoomActive", "leftCabActive", "rightCabActive")
            and value == "true"
        ):
            label = name.removesuffix("Active")
        if label:
            blocks.append((label, field, replacement))
    return blocks


def save_audio(path: Path, audio: np.ndarray, excerpt: bool = False) -> None:
    if excerpt:
        audio = audio[:, COMPARE_START:COMPARE_STOP]
    subtype = "FLOAT" if path.suffix == ".wav" else "PCM_24"
    sf.write(path, audio.T, RATE, subtype=subtype)


def save_matched_excerpt(
    first_path: Path, second_path: Path, first: np.ndarray, second: np.ndarray
) -> dict[str, Any]:
    clips = [audio[:, COMPARE_START:COMPARE_STOP] for audio in (first, second)]
    input_rms = [db(rms(clip)) for clip in clips]
    if min(input_rms) <= FLOOR_DB:
        return {"status": "floor_censored", "input_rms_dbfs": input_rms}
    first_clip, second_clip, gains = matched(*clips)
    saved_rms = []
    for path, clip in zip((first_path, second_path), (first_clip, second_clip)):
        save_audio(path, clip)
        saved, rate = sf.read(path, dtype="float32", always_2d=True)
        if rate != RATE or saved.shape != clip.T.shape:
            raise ValueError(f"Unexpected exported comparison layout: {path}")
        saved_rms.append(db(rms(saved)))
    mismatch = abs(saved_rms[0] - saved_rms[1])
    if mismatch > CLIP_RMS_TOLERANCE_DB:
        raise ValueError(f"Exported excerpt RMS mismatch: {mismatch:.3f} dB")
    return {
        "status": "verified", "input_rms_dbfs": input_rms, "gains": gains,
        "saved_rms_dbfs": saved_rms, "absolute_saved_rms_difference_db": mismatch,
        "tolerance_db": CLIP_RMS_TOLERANCE_DB,
    }


def delta(base: dict[str, Any], other: dict[str, Any]) -> dict[str, Any]:
    return {
        "other_minus_base_active_rms_db": other["active_rms_dbfs"] - base["active_rms_dbfs"],
        "other_minus_base_crest_db": other["active_crest_db"] - base["active_crest_db"],
        "other_minus_base_high_low_ratio_db": other["high_low_ratio_db"] - base["high_low_ratio_db"],
        "other_minus_base_band_level_db": {
            band: level - base["active_band_rms_dbfs"][band]
            for band, level in other["active_band_rms_dbfs"].items()
        },
        "other_minus_base_tail_1s_rms_db": [
            observed_difference(other_window, base_window)
            for base_window, other_window in zip(
                base["tail_1s_rms_dbfs"], other["tail_1s_rms_dbfs"]
            )
        ],
    }


def transfer_features(measure: dict[str, Any], source: dict[str, Any]) -> dict[str, float]:
    keys = ("active_rms_dbfs", "active_crest_db", "high_low_ratio_db")
    return {key: measure[key] - source[key] for key in keys}


def comparison_features(measure: dict[str, Any]) -> dict[str, float | None]:
    keys = (
        "peak_dbfs", "active_peak_dbfs", "active_rms_dbfs", "active_crest_db",
        "high_low_ratio_db", "stereo_difference_db", "stereo_correlation",
        "tail_first_second_relative_db",
    )
    features = {key: measure.get(key) for key in keys}
    for key, value in measure["active_band_rms_dbfs"].items():
        features[f"band_{key}_dbfs"] = value if value > FLOOR_DB else None
    for index, value in enumerate(measure["tail_1s_rms_dbfs"], 1):
        features[f"tail_second_{index}_dbfs"] = value if value > FLOOR_DB else None
    return features


def feature_changes(
    reference: dict[str, Any], changed: dict[str, Any]
) -> dict[str, float | None]:
    before = comparison_features(reference)
    after = comparison_features(changed)
    return {
        key: value - before[key] if value is not None and before[key] is not None else None
        for key, value in after.items()
    }


def repeat_comparison(
    changes: dict[str, float | None], *repeats: dict[str, float | None]
) -> dict[str, Any]:
    comparison = {}
    for key, change in changes.items():
        variation = [repeat.get(key) for repeat in repeats]
        peak = max((abs(value) for value in variation if value is not None), default=None)
        margin = 0.001 if key == "stereo_correlation" else REPEAT_MARGIN_DB
        limit = peak + margin if peak is not None else None
        exceeds = abs(change) > limit if change is not None and limit is not None else None
        comparison[key] = {
            "change": change, "same_state_changes": variation, "observed_variation": peak,
            "required_magnitude": limit, "exceeds_observed_variation": exceeds,
            "direction": ("increase" if change > 0 else "decrease") if exceeds else "uncertain",
        }
    return comparison


def compare_directions(predicted: dict[str, Any], observed: dict[str, Any]) -> dict[str, str]:
    decisions = {}
    for key, prediction in predicted.items():
        actual = observed.get(key, {}).get("direction", "uncertain")
        expected = prediction["direction"]
        if expected == "uncertain" or actual == "uncertain":
            decisions[key] = "uncertain"
        else:
            decisions[key] = "matches" if expected == actual else "opposite"
    return decisions


def relative_waveform_difference(reference: np.ndarray, changed: np.ndarray,
                                 reference_rms_dbfs: float) -> float:
    return db(rms(changed - reference)) - reference_rms_dbfs


def waveform_variation_limit(observed_variation_db: float) -> float:
    return max(-80, observed_variation_db + 3)


def measure_repeat(
    plugin: Any,
    envelope: dict[str, Any],
    original: ET.Element,
    plugin_name: str,
    dry: np.ndarray,
    recorded: np.ndarray,
    reference: dict[str, Any],
) -> dict[str, Any]:
    set_state(plugin, envelope, original)
    repeated, preroll = render(plugin, dry)
    _, after = au_state(plugin.raw_state)
    verification = compare_state(fields(original), fields(after), plugin_name)
    repeated_measure = metrics(repeated)
    return {
        "status": (
            "invalid" if verification["differences"] or signal_is_weak(repeated_measure, preroll)
            else "measured"
        ),
        "post_render_state_verification": verification,
        "relative_waveform_difference_db": relative_waveform_difference(
            recorded, repeated, reference["active_rms_dbfs"]
        ),
        "preroll_rms_dbfs": preroll,
        "render": repeated_measure,
        "delta": delta(reference, repeated_measure),
        "feature_changes": feature_changes(reference, repeated_measure),
    }


def process_job(job: dict[str, Any], output: Path, evidence: dict[str, Any]) -> None:
    evidence["stage"] = "preset_load"
    plugin_name = job["plugin"]
    preset = Path(job["preset"])
    if not preset.is_absolute():
        raise ValueError("Preset path must be absolute")
    preset_hash = hash_file(preset)
    evidence["preset_sha256"] = preset_hash
    if job.get("preset_sha256") and preset_hash != job["preset_sha256"]:
        raise ValueError("Preset hash differs from the queued version")
    source = preset_model(
        preset, plugin_name, model_error="Preset must contain exactly one appModel"
    )
    expected = fields(source)
    evidence["stage"] = "au_state_load"
    write_evidence(output, evidence)
    component = COMPONENTS / f"{plugin_name}.component"
    plugin = au_host.load_plugin(str(component))
    evidence["component_path"] = str(component)
    evidence["au_name"] = plugin.name
    evidence["component_version"] = plistlib.loads(
        (component / "Contents" / "Info.plist").read_bytes()
    ).get("CFBundleShortVersionString")
    envelope, model = au_state(plugin.raw_state)
    merge_state(model, source)
    applied, initialization = prime(plugin, envelope, model, plugin_name)
    evidence["host_initialization"] = initialization
    if initialization["reapplied_state_verification"]["differences"]:
        raise ValueError("Original AU state differed after initialization")
    baseline_fields = fields(applied)
    verification = compare_state(expected, baseline_fields, plugin_name, compare_factory_state=True)
    evidence["preset_state_verification"] = verification
    if verification["differences"]:
        raise ValueError(f"AU state differs from {len(verification['differences'])} preset fields")
    (output / "chain.xml").write_bytes(ET.tostring(applied, encoding="utf-8"))
    evidence["chain_xml"] = "chain.xml"
    blocks = select_blocks(source, plugin_name)
    evidence["chain"] = {
        "app_model": dict(applied.attrib),
        "selected_amp_model": AMP_MODELS[plugin_name][int(source.attrib["selectedAmp"])],
        "switches": {
            field_name(field): value
            for field, value in baseline_fields.items()
            if field[1].endswith("Active") or field[1] == "sectionActiveInternal"
        },
        "active_blocks": [name for name, _, _ in blocks],
        "ablation_scope": (
            "One amp, cabinet, wah, or multivoicer section at a time; active individual "
            "pre/post effects and mic/room paths; selected amp EQ and compressor only. "
            "Aggregate pre/post FX switches and individual multivoicer voices are excluded."
        ),
    }
    evidence["stage"] = "dry_input"
    measurements = evidence["positions"]
    dry = {}
    for position, name in DI_NAMES.items():
        path = DI_ROOT / name
        data, rate = sf.read(path, dtype="float32", always_2d=True)
        if rate != RATE or data.shape[1] != 1 or data.shape[0] < ACTIVE_END:
            raise ValueError(f"Unexpected DI layout: {path}, {rate} Hz, {data.shape}")
        if not np.isfinite(data).all():
            raise ValueError(f"Non-finite DI input: {path}")
        dry[position] = data.T
        source_measure = metrics(data.T)
        measurements[position] = {
            "di_path": str(path),
            "di_sha256": hash_file(path),
            "di": source_measure,
        }
        if signal_is_weak(source_measure, FLOOR_DB):
            raise ValueError(f"Silent or weak DI input: {position}")

    audio = output / "audio"
    audio.mkdir(exist_ok=True)
    full_p3 = None
    holdout: dict[str, Any] = evidence["holdout"]
    valid_baselines = []
    for position in (*DESIGN_POSITIONS, *HOLDOUT_NEIGHBORS):
        if position == "P2" and len(valid_baselines) == len(DESIGN_POSITIONS):
            holdout["predictions"] = {
                key: {
                    metric: (
                        measurements[left]["transfer"][metric]
                        + measurements[right]["transfer"][metric]
                    ) / 2
                    for metric in measurements[left]["transfer"]
                }
                for key, (left, right) in HOLDOUT_NEIGHBORS.items()
            }
            holdout["prediction_same_state_variation"] = {
                key: {
                    metric: max(
                        abs(measurements[left]["repeat"]["feature_changes"][metric]),
                        abs(measurements[right]["repeat"]["feature_changes"][metric]),
                    )
                    for metric in measurements[left]["transfer"]
                }
                for key, (left, right) in HOLDOUT_NEIGHBORS.items()
            }
            write_evidence(output, evidence)
        evidence["stage"] = f"render_{position}"
        item = measurements[position]
        try:
            rendered, noise = render(plugin, dry[position])
            observed = metrics(rendered)
            item.update(render=observed, preroll_rms_dbfs=noise)
            state_check = compare_state(
                expected, readback_fields(plugin), plugin_name, compare_factory_state=True
            )
            item["post_render_state_verification"] = state_check
            if state_check["differences"]:
                raise ValueError("AU preset state changed during rendering")
            if signal_is_weak(observed, noise):
                item.update(status="failed", error="Silent, weak, or noise-dominated AU output")
                write_evidence(output, evidence)
                continue
            repetition = measure_repeat(
                plugin, envelope, applied, plugin_name, dry[position], rendered, observed
            )
            item["repeat"] = repetition
            if repetition["status"] != "measured":
                raise ValueError("Same-state repeat did not recover a usable verified signal")
            raw_path = audio / f"{position}-full-stereo.wav"
            save_audio(raw_path, rendered)
            dry_ab, wet_ab, gains = matched(dry[position], rendered)
            matched_dir = audio / "gain-matched"
            matched_dir.mkdir(exist_ok=True)
            di_path = matched_dir / f"{position}-di.flac"
            wet_path = matched_dir / f"{position}-wet.flac"
            excerpt = save_matched_excerpt(
                di_path, wet_path, np.repeat(dry[position], 2, axis=0), rendered
            )
            matched_dry_measure = metrics(dry_ab)
            matched_wet_measure = metrics(wet_ab)
            item.update(
                status="complete",
                audio={
                    "raw": str(raw_path.relative_to(output)),
                    "matched_di": str(di_path.relative_to(output)) if di_path.is_file() else None,
                    "matched_wet": str(wet_path.relative_to(output)) if wet_path.is_file() else None,
                },
                saved_comparison=excerpt,
                gain_match=gains,
                gain_matched_di=matched_dry_measure,
                gain_matched_render=matched_wet_measure,
                dry_to_render_delta=delta(item["di"], observed),
                matched_dry_to_render_delta=delta(matched_dry_measure, matched_wet_measure),
                transfer=transfer_features(observed, item["di"]),
            )
            valid_baselines.append(position)
            if position == "P3":
                full_p3 = rendered
            if position in holdout.get("predictions", {}):
                prediction = holdout["predictions"][position]
                holdout["observations"][position] = {
                    "transfer": item["transfer"],
                    "actual_minus_prediction_db": {
                        key: item["transfer"][key] - predicted for key, predicted in prediction.items()
                    },
                    "direction_vs_prediction": compare_directions(
                        repeat_comparison(prediction, holdout["prediction_same_state_variation"][position]),
                        repeat_comparison(item["transfer"], repetition["feature_changes"]),
                    ),
                }
        except (RuntimeError, ValueError, OSError) as exc:
            item.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        write_evidence(output, evidence)
    holdout["status"] = "measured" if len(holdout["observations"]) == 2 else "incomplete"

    evidence["stage"] = "ablation"
    if full_p3 is None:
        evidence["ablation_status"] = "skipped_without_valid_p3"
    else:
        matched_dir = audio / "ablation"
        matched_dir.mkdir(exist_ok=True)
        base = measurements["P3"]["render"]
        repetition = measurements["P3"]["repeat"]
        evidence["baseline_repeat"] = repetition
        evidence["ablation_status"] = "complete"
        for label, field, replacement in blocks:
            item = {
                "field": field_name(field),
                "from": baseline_fields[field],
                "to": replacement,
            }
            evidence["ablations"][label] = item
            modified = changed_state(
                applied, field, replacement,
                missing_message=f"AU state field does not exist: {field_name(field)}",
            )
            try:
                set_state(plugin, envelope, modified)
                changed = readback_fields(plugin)
                requested = fields(modified)
                internal = None
                if (
                    plugin_name == "Archetype Tim Henson X"
                    and label == "cab"
                    and field[1] == "sectionActive"
                ):
                    internal = (field[0], "sectionActiveInternal")
                if (
                    plugin_name == "Archetype John Mayer X"
                    and label == "doubler"
                    and field[1] == "doublerActive"
                ):
                    internal = ((*field[0], "subModels", "cabParameters"), "cabStereo")
                coupled_switch = (
                    internal is not None
                    and requested.get(internal) == "true"
                    and changed.get(internal) == replacement == "false"
                )
                expected_after = requested.copy()
                if internal is not None and coupled_switch:
                    item["coupled_readback"] = {
                        "field": field_name(internal),
                        "off": {
                            "original": baseline_fields[internal],
                            "requested": requested[internal],
                            "readback": changed[internal],
                        },
                    }
                    expected_after[internal] = replacement
                differences = compare_state(expected_after, changed, plugin_name)
                item["state_verification"] = differences
                item["readback"] = changed.get(field)
                if differences["differences"]:
                    raise ValueError("AU did not retain the requested single-block change")
                wet, noise = render(plugin, dry["P3"])
                _, final_state = au_state(plugin.raw_state)
                final_fields = fields(final_state)
                item["post_render_state_verification"] = compare_state(
                    expected_after, final_fields, plugin_name
                )
                if item["post_render_state_verification"]["differences"]:
                    raise ValueError("AU block state changed during rendering")
                if internal is not None and coupled_switch:
                    restored = copy.deepcopy(final_state)
                    control = restored.find("/".join(field[0][1:]))
                    if control is None:
                        raise ValueError("AU control node missing during restore")
                    control.set(field[1], baseline_fields[field])
                    set_state(plugin, envelope, restored)
                    restored_fields = readback_fields(plugin)
                    item["coupled_readback"]["on"] = {
                        "original": final_fields[internal],
                        "requested": final_fields[internal],
                        "readback": restored_fields.get(internal),
                        "control_readback": restored_fields.get(field),
                    }
                    restoration = compare_state(baseline_fields, restored_fields, plugin_name)
                    item["coupled_readback"]["restore_verification"] = restoration
                    if restoration["differences"]:
                        raise ValueError("AU coupled flags did not restore with a single switch")
                observed = metrics(wet)
                difference = relative_waveform_difference(full_p3, wet, base["active_rms_dbfs"])
                repeat_floor = waveform_variation_limit(repetition["relative_waveform_difference_db"])
                item.update(
                    render=observed,
                    preroll_rms_dbfs=noise,
                    raw_delta=delta(base, observed),
                    relative_waveform_difference_db=difference,
                    waveform_repeatability={
                        "observed_variation_db": repetition["relative_waveform_difference_db"],
                        "required_difference_db": repeat_floor,
                        "exceeds_observed_variation": difference > repeat_floor,
                    },
                    metric_repeatability=repeat_comparison(
                        feature_changes(base, observed), repetition["feature_changes"]
                    ),
                )
                if signal_is_weak(observed, noise):
                    recovery = check_restored_signal(
                        plugin, envelope, applied, dry["P3"], plugin_name
                    )
                    item["original_state_recovery"] = recovery
                    if not recovery["passed"]:
                        raise ValueError("Original state did not recover a usable signal")
                    item["status"] = "measured_weak"
                    item["reason"] = "Ablation produced weak output. Gain match omitted."
                else:
                    base_ab, wet_ab, gains = matched(full_p3, wet)
                    base_name = f"audio/ablation/{label}-on.flac"
                    wet_name = f"audio/ablation/{label}-off.flac"
                    excerpt = save_matched_excerpt(output / base_name, output / wet_name, full_p3, wet)
                    item.update(
                        status="measured",
                        audio={
                            "base": base_name if excerpt["status"] == "verified" else None,
                            "block_off": wet_name if excerpt["status"] == "verified" else None,
                        },
                        saved_comparison=excerpt,
                        gain_match=gains,
                        gain_matched_delta=delta(metrics(base_ab), metrics(wet_ab)),
                    )
            except (RuntimeError, ValueError, OSError) as exc:
                item.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                evidence["ablation_status"] = "partial"
            write_evidence(output, evidence)
    if len(valid_baselines) == len(DI_NAMES) and evidence["ablation_status"] == "complete":
        evidence["status"] = "complete"
        evidence["stage"] = "complete"
    else:
        evidence["status"] = "partial" if valid_baselines else "failed"
        if len(valid_baselines) != len(DI_NAMES):
            evidence["stage"] = "render_validation"
        evidence["error"] = (
            f"{len(valid_baselines)}/{len(DI_NAMES)} usable preset renders; "
            f"ablation {evidence['ablation_status']}"
        )


def main() -> int:
    if len(sys.argv) != 3:
        print("Usage: worker.py JOB_JSON OUTPUT_DIR", file=sys.stderr)
        return 2
    job_path, output = map(Path, sys.argv[1:])
    output.mkdir(parents=True, exist_ok=True)
    evidence: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "stage": "job_load",
        "measurement_scope": "Offline machine measurements; no listening or hardware verification.",
        "code_sha256": code_hashes(),
        "sample_rate": RATE,
        "buffer_size": BUFFER_SIZE,
        "active_window_seconds": [0, ACTIVE_END / RATE],
        "preroll_seconds": PREROLL / RATE,
        "tail": {"starts_at": "end of source DI", "duration_seconds": POSTROLL / RATE},
        "dbfs_floor": FLOOR_DB,
        "censored_metrics": (
            "Absolute measurements use the dBFS floor. Tail or stereo ratios and tail deltas "
            "are null when a compared value is at that floor."
        ),
        "silent_check": {
            "minimum_active_rms_dbfs": MIN_RMS,
            "minimum_active_peak_dbfs": MIN_PEAK,
            "minimum_active_rms_above_preroll_db": 3,
        },
        "channel_policy": "Mono DI copied to both inputs to capture stereo AU output.",
        "comparison_excerpt_seconds": [COMPARE_START / RATE, COMPARE_STOP / RATE],
        "comparison_gain_policy": (
            "Full metrics match the active window. Saved clips independently match the excerpt RMS. "
            "Both use a shared -1 dBFS peak ceiling."
        ),
        "repeatability_policy": (
            "Same state and same input after reapplying the original state. Changes exceed the "
            "observed magnitude plus 0.1 dB (0.001 for correlation). This is a measured variation "
            "from the recorded repeat, not a statistical uncertainty interval."
        ),
        "ablation_position": "P3",
        "ablation_reference": "Full preset versus one disabled block, with the same DI and reset.",
        "positions": {},
        "ablations": {},
        "holdout": {
            "model": "Mean transfer of adjacent design positions; fixed before holdout renders.",
            "design_positions": DESIGN_POSITIONS,
            "holdout_neighbors": HOLDOUT_NEIGHBORS,
            "observations": {},
        },
    }
    write_evidence(output, evidence)
    try:
        job = json.loads(job_path.read_text())
        evidence["job"] = job
        process_job(job, output, evidence)
    except Exception as exc:
        evidence["status"] = "failed"
        evidence["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    write_evidence(output, evidence)
    print(f"{evidence['status']}: {output / 'evidence.json'}", flush=True)
    return 0 if evidence["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
