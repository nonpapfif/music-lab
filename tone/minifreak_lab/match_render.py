"""Render MIDI phrases on a fresh MiniFreak V instance and verify editable state."""

import hashlib
import math
import plistlib
import re
import threading
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass, replace
from importlib.metadata import version
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, Self
from zipfile import ZipFile

import numpy as np
from numpy.typing import NDArray
from pedalboard import load_plugin  # type: ignore[attr-defined]
from pedalboard.io import AudioFile

from .__main__ import saved_version
from .audio import snapshot, verify_changes
from .exchange import write_mnfx
from .match_midi import MidiPhrase, read_midi
from .presets import (
    PLUGIN,
    RESOURCES,
    Preset,
    enum_label,
    parameter_definitions,
    unwrap_vstpreset,
    version_tuple,
    wrap_vstpreset,
)

_HOST_LOCK = threading.Lock()
_DERIVED_MACRO_VALUE = re.compile(r"Macro[12]_(?:Amount|(?:Base|Min|Max|Total)Value)\d+")
_EDIT_DERIVED_MACRO_VALUE = re.compile(r"__Macro[1-4]|Macro[34]_TotalValue\d+")
_WET_LABELS = {"Dry / Wet", "Dry/Wet"}
_TIME_LABELS = {"Time", "Decay", "Rate"}
_OSCILLATOR_PROCESSORS = {
    "Multi Filter",
    "Surgeon Filter",
    "Comb Filter",
    "Phaser Filter",
    "Destroy",
}
_CONTROLLER_NAMES = {
    "Vcf_Cutoff": "cutoff",
    "Vcf_Resonance": "reso",
    "Vcf_EnvAmount": "env_amt",
    **{f"Env_{label}": label.lower() for label in ("Attack", "Decay", "Sustain", "Release")},
    **{
        f"FX{slot}_Param{knob}": f"{label}_{slot}"
        for slot in (1, 2, 3)
        for knob, label in enumerate(("time", "intensity", "amount"), 1)
    },
}


class SilentRenderError(RuntimeError):
    """A valid preset and phrase produced no usable signal."""


@dataclass(frozen=True)
class RenderConfig:
    sample_rate: int = 48000
    buffer_size: int = 512
    tail_seconds: float = 1.0

    def __post_init__(self) -> None:
        if type(self.sample_rate) is not int or self.sample_rate <= 0:
            raise ValueError("Sample rate must be a positive integer")
        if type(self.buffer_size) is not int or self.buffer_size <= 0:
            raise ValueError("Buffer size must be a positive integer")
        if not math.isfinite(self.tail_seconds) or self.tail_seconds < 0:
            raise ValueError("Tail duration must be a nonnegative finite number")


@dataclass(frozen=True)
class RawParameter:
    name: str
    label: str
    value: float
    minimum: float = 0.0
    maximum: float = 1.0
    mapped_minimum: float = 0.0
    mapped_maximum: float = 1.0
    unit: str | None = None


@dataclass(frozen=True)
class OscillatorEngine:
    id: int
    label: str
    value: float
    role: Literal["source", "processor", "hybrid", "external", "reserved"]


@dataclass(frozen=True)
class OscillatorSlot:
    slot: int
    type_key: str
    engine: OscillatorEngine
    engines: tuple[OscillatorEngine, ...]
    coarse: RawParameter
    fine: RawParameter
    level: RawParameter
    coarse_values: tuple[tuple[int, float], ...]
    fine_values: tuple[tuple[int, float], ...]
    knobs: tuple[RawParameter, ...]
    path_active: bool


@dataclass(frozen=True)
class EffectSlot:
    slot: int
    enabled: bool
    algorithm: str
    mode: str | None
    routing: str | None
    wet: RawParameter | None
    time: RawParameter | None


@dataclass(frozen=True)
class PatchInspection:
    name: str
    raw_values: dict[str, float]
    parameters: dict[str, RawParameter]
    fx_slots: tuple[EffectSlot, ...]
    external_input: tuple[str, ...]
    oscillators: tuple[OscillatorSlot, ...] = ()


@dataclass(frozen=True)
class RenderedPhrase:
    audio: NDArray[np.float32]
    sample_rate: int
    preset_state: bytes
    raw_readback: dict[str, float]
    plugin_version: str


def write_raw_wav(path: Path, audio: NDArray[np.float32], sample_rate: int) -> None:
    """Write unclipped IEEE float32 PCM, including samples beyond full scale."""
    with path.open("xb") as handle:
        with AudioFile(handle, "w", sample_rate, audio.shape[0], bit_depth=32, format="wav") as wav:
            wav.write(audio)


def _read_source(path: Path) -> tuple[Preset, bytes | None]:
    if path.suffix.lower() == ".mnfx":
        with ZipFile(path) as archive:
            members = [entry for entry in archive.infolist() if not entry.is_dir()]
            if len(members) != 1:
                raise ValueError("Expected one preset in the MNFX archive")
            return Preset.parse(archive.read(members[0])), None
    data = path.read_bytes()
    if data.startswith(b"VST3"):
        return Preset.parse(unwrap_vstpreset(data)), data
    return Preset.parse(data), None


def _unchanged_settings(before: Preset, after: Preset, edits: Mapping[str, float]) -> None:
    for name in (before.values.keys() | after.values.keys()) - edits.keys():
        if _DERIVED_MACRO_VALUE.fullmatch(name) or (
            edits and _EDIT_DERIVED_MACRO_VALUE.fullmatch(name)
        ):
            continue
        old, new = before.values.get(name), after.values.get(name)
        if old is None or new is None or not math.isclose(old, new, abs_tol=2e-7):
            raise RuntimeError(f"MiniFreak changed unedited setting {name}: {old} -> {new}")


def _continuous_ranges(resources: Path) -> dict[str, tuple[float, float]]:
    ranges = {}
    for name in ("minifreak_vst_params.xml", "minifreak_internal_params.xml"):
        for node in ET.parse(resources / name).iter("param"):
            minimum, maximum = node.get("mapping-min"), node.get("mapping-max")
            if minimum is not None and maximum is not None:
                low, high = float(minimum), float(maximum)
                if math.isfinite(low) and math.isfinite(high) and low < high:
                    ranges[node.attrib["name"]] = (low, high)
    return ranges


def _oscillator_engines(
    parameters: ET.Element, slot: int, saved: str
) -> tuple[OscillatorEngine, ...]:
    parameter = parameters.find(f"param[@name='Osc{slot}_Type']")
    if parameter is None:
        raise ValueError(f"No oscillator type definition for slot {slot}")
    references = [
        ref
        for ref in parameter.findall("item_list")
        if version_tuple(ref.attrib["version"]) <= version_tuple(saved)
    ]
    if not references:
        raise ValueError(f"No oscillator type list for slot {slot} at version {saved}")
    reference = max(references, key=lambda node: version_tuple(node.attrib["version"]))
    items = parameters.findall(f"item_list[@name='{reference.attrib['name']}']/item")
    if len(items) < 2:
        raise ValueError(f"Incomplete oscillator type list for slot {slot} at version {saved}")
    roles: dict[str, Literal["processor", "hybrid", "external", "reserved"]] = {
        **dict.fromkeys(_OSCILLATOR_PROCESSORS, "processor"),
        "FM / RM": "hybrid",
        "Audio In": "external",
        "Dummy": "reserved",
    }
    return tuple(
        OscillatorEngine(
            int(item.attrib["processorvalue"]),
            item.attrib["text"],
            index / (len(items) - 1),
            roles.get(item.attrib["text"], "source"),
        )
        for index, item in enumerate(items)
    )


def _tune_values(interface: ET.Element, name: str) -> tuple[tuple[int, float], ...]:
    item = interface.find(f"item_list[@name='{name}TuneList']/item")
    if item is None:
        raise ValueError(f"Missing oscillator {name.lower()} tune range")
    low, high = int(item.attrib["from"]), int(item.attrib["to"])
    return tuple((value, (value - low) / (high - low)) for value in range(low, high + 1))


class MiniFreakRenderer:
    """Share one host configuration while isolating each preset load and render.

    MIDI tempo maps establish event times. Pedalboard's instrument API has no
    host transport or sidechain input, so synchronized DSP uses the offline
    host's own clock and the patch has no external signal.
    """

    def __init__(
        self,
        plugin_path: Path | None = None,
        midi_path: Path | None = None,
        config: RenderConfig | None = None,
    ) -> None:
        self.plugin_path = (plugin_path or PLUGIN).expanduser().resolve()
        self.config = config or RenderConfig()
        self.midi_info = read_midi(midi_path) if midi_path is not None else None
        with (self.plugin_path / "Contents/Info.plist").open("rb") as handle:
            metadata = plistlib.load(handle)
        self.plugin_version = str(metadata["CFBundleShortVersionString"])
        executable = self.plugin_path / "Contents/MacOS" / metadata["CFBundleExecutable"]
        with executable.open("rb") as handle:
            executable_digest = hashlib.file_digest(handle, "sha256").hexdigest()
        self.plugin_identity = (
            f"{self.plugin_path}|{self.plugin_version}|{metadata['CFBundleVersion']}|"
            f"{executable_digest}|pedalboard-{version('pedalboard')}"
        )
        sibling_resources = self.plugin_path.parent / "resources"
        self._resources = sibling_resources if sibling_resources.is_dir() else RESOURCES
        self._vst_parameters = ET.parse(self._resources / "minifreak_vst_params.xml").getroot()
        self._engine_domains = {
            slot: _oscillator_engines(self._vst_parameters, slot, self.plugin_version)
            for slot in (1, 2)
        }
        interface = ET.parse(self._resources / "MiniFreak V.xml").getroot()
        self._coarse_values = _tune_values(interface, "Coarse")
        self._fine_values = _tune_values(interface, "Fine")

    def _engine(self, slot: int, raw: float, saved: str) -> OscillatorEngine:
        domain = (
            self._engine_domains[slot]
            if saved == self.plugin_version
            else _oscillator_engines(self._vst_parameters, slot, saved)
        )
        if not 0 <= raw <= 1:
            raise ValueError(f"Expected normalized oscillator type for slot {slot}")
        return domain[round(raw * (len(domain) - 1))]

    def _check_loaded_engines(self, plugin: Any, source: Preset, current: Preset) -> None:
        source_version = saved_version(source)
        current_version = saved_version(current)
        for slot in (1, 2):
            key = f"Osc{slot}_Type"
            if key not in source.values or key not in current.values:
                raise ValueError(f"Missing MiniFreak setting {key}")
            expected = self._engine(slot, source.values[key], source_version)
            actual = self._engine(slot, current.values[key], current_version)
            label = plugin.parameters[f"osc{slot}_type"].string_value
            if expected.id != actual.id or actual.label != label:
                raise RuntimeError(
                    f"MiniFreak oscillator {slot} type mismatch: "
                    f"{expected.label} -> {actual.label} ({label})"
                )

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        return None

    def _load(self, source: Path | bytes, edits: Mapping[str, float]) -> Any:
        preset, vst = (
            (Preset.parse(unwrap_vstpreset(source)), source)
            if isinstance(source, bytes)
            else _read_source(source)
        )
        plugin: Any = load_plugin(str(self.plugin_path))
        if plugin.name != "MiniFreak V" or not plugin.is_instrument:
            raise ValueError("Expected the MiniFreak V instrument")
        template = plugin.preset_data
        if vst is not None and vst[8:40] != template[8:40]:
            raise ValueError("VST3 preset belongs to a different instrument")
        plugin.preset_data = vst if vst is not None else wrap_vstpreset(preset.data, template)
        # Loading component state alone can leave Arturia's controller out of sync.
        plugin.raw_state = plugin.raw_state
        current = snapshot(plugin)
        if current.name != preset.name:
            raise RuntimeError(f"MiniFreak did not load preset {preset.name!r}")
        self._check_loaded_engines(plugin, preset, current)
        if vst is not None:
            _unchanged_settings(preset, current, {})
        if edits:
            for slot, domain in self._engine_domains.items():
                key = f"Osc{slot}_Type"
                if key not in edits:
                    continue
                requested = edits[key]
                if isinstance(requested, bool) or not any(
                    engine.role not in {"reserved", "external"}
                    and math.isclose(engine.value, requested, abs_tol=2e-7)
                    for engine in domain
                ):
                    raise ValueError(f"Expected a supported discrete oscillator type: {key}")
            archive_edits = {key: val for key, val in edits.items() if key not in _CONTROLLER_NAMES}
            changed = current
            if archive_edits:
                changed = current.change(archive_edits)
                plugin.preset_data = wrap_vstpreset(changed.data, plugin.preset_data)
                plugin.raw_state = plugin.raw_state
            for key, value in edits.items():
                if key in _CONTROLLER_NAMES:
                    if key not in current.values or isinstance(value, bool) or not 0 <= value <= 1:
                        raise ValueError(f"Expected normalized MiniFreak controller value: {key}")
                    # The VST controller also updates derived state for macro-assigned knobs.
                    plugin.parameters[_CONTROLLER_NAMES[key]].raw_value = value
            plugin.raw_state = plugin.raw_state
            verify_changes(plugin, dict(edits))
            for key, value in edits.items():
                if key in _CONTROLLER_NAMES:
                    raw = plugin.parameters[_CONTROLLER_NAMES[key]].raw_value
                    if not math.isclose(raw, value, abs_tol=0.0002):
                        raise RuntimeError(
                            f"MiniFreak controller mismatch: {key}: {raw} != {value}"
                        )
            after = snapshot(plugin)
            self._check_loaded_engines(plugin, changed, after)
            _unchanged_settings(current, after, edits)
        return plugin

    def inspect(self, preset: Path) -> PatchInspection:
        with _HOST_LOCK:
            plugin = self._load(preset, {})
            state = snapshot(plugin)
            del plugin
        definitions = parameter_definitions(self._resources)
        ranges = _continuous_ranges(self._resources)
        synth_path = self._resources / "screens/synth.xml"
        synth_text = synth_path.read_text(encoding="utf-8")
        if "<template:" in synth_text and "xmlns:template=" not in synth_text:
            synth_text = synth_text.replace(
                "<rootnode ", '<rootnode xmlns:template="urn:arturia:template" ', 1
            )
        synth = ET.fromstring(synth_text)
        labels = {
            converter.attrib["title"]: [child.attrib["string"] for child in converter]
            for converter in synth.iter("discrete_param_converter")
            if converter.attrib.get("title", "").startswith("FX_${FX_IDX} Param")
        }
        modes = ET.parse(self._resources / "minifreak_fx_presets_params.xml")
        mode_tabs = synth.find(".//tabbed_group[@title='FX${FX_IDX} Presets Tabbed Group']")
        mode_keys = (
            [node.attrib["component"] for node in mode_tabs.findall("controller")]
            if mode_tabs is not None
            else []
        )
        state_version = saved_version(state)
        parameters = {
            name: RawParameter(
                name,
                definitions[name]["label"],
                value,
                mapped_minimum=ranges[name][0],
                mapped_maximum=ranges[name][1],
            )
            for name, value in state.values.items()
            if name in ranges and name in definitions and 0 <= value <= 1
        }

        oscillators = self._inspect_oscillators(state, synth, parameters)
        slots = []
        external = [
            f"Oscillator {slot.slot} Audio In"
            for slot in oscillators
            if slot.engine.role == "external"
        ]
        for slot in (1, 2, 3):
            prefix = f"FX{slot}_"
            type_key = prefix + "Type"
            algorithm = enum_label(definitions[type_key], state.values[type_key], state_version)
            enabled = state.values[prefix + "Enable"] > 0.5
            if algorithm is None:
                raise RuntimeError(f"Could not decode MiniFreak FX slot {slot} type")
            if enabled and algorithm == "Vocoder (Ext)":
                external.append(f"FX {slot} external vocoder")

            routing_key = f"{algorithm}_Routing"
            routing = None
            if routing_key in definitions and routing_key in state.values:
                routing = enum_label(
                    definitions[routing_key], state.values[routing_key], state_version
                )
            mode = None
            # UI converter rows are indexed by the installed processor FX enum.
            algorithm_value = state.values[type_key]
            if mode_keys and prefix + "Opt1" in state.values:
                mode_key = mode_keys[round(algorithm_value * (len(mode_keys) - 1))]
                mode_key = mode_key.replace("${FX_IDX}", str(slot))
                mode_param = modes.find(f"param[@name='{mode_key}']")
                if mode_param is not None:
                    items = [item.attrib["text"] for item in mode_param.findall("item")]
                    mode = enum_label(
                        {"items": items, "versions": {}},
                        state.values[prefix + "Opt1"],
                        state_version,
                    )

            wet, time = None, None
            for knob in (1, 2, 3):
                choices = labels.get(f"FX_${{FX_IDX}} Param{knob} text", [])
                key = prefix + f"Param{knob}"
                if not choices or key not in parameters:
                    continue
                label = choices[round(algorithm_value * (len(choices) - 1))]
                control = replace(parameters[key], label=label)
                parameters[key] = control
                if enabled and (label in _WET_LABELS or (routing and label == "Level")):
                    wet = control
                if enabled and label in _TIME_LABELS:
                    time = control
            slots.append(EffectSlot(slot, enabled, algorithm, mode, routing, wet, time))
        return PatchInspection(
            state.name, state.values, parameters, tuple(slots), tuple(external), oscillators
        )

    def _inspect_oscillators(
        self,
        state: Preset,
        synth: ET.Element,
        parameters: dict[str, RawParameter],
    ) -> tuple[OscillatorSlot, ...]:
        state_version = saved_version(state)
        slots = []
        for slot in (1, 2):
            prefix = f"Osc{slot}_"
            type_key = prefix + "Type"
            engine = self._engine(slot, state.values[type_key], state_version)
            coarse_key, fine_key = prefix + "CoarseTune", prefix + "FineTune"
            for key, grid, unit in (
                (coarse_key, self._coarse_values, "st"),
                (fine_key, self._fine_values, "ct"),
            ):
                parameters[key] = replace(
                    parameters[key],
                    mapped_minimum=grid[0][0],
                    mapped_maximum=grid[-1][0],
                    unit=unit,
                )
            knobs = []
            for number in (1, 2, 3):
                key = prefix + f"Param{number}"
                labels = synth.findall(f".//discrete_param_converter[@title='{key} text']/child")
                if not labels or engine.id >= len(labels):
                    raise ValueError(f"Missing oscillator control label: {key} for {engine.label}")
                parameters[key] = replace(parameters[key], label=labels[engine.id].attrib["string"])
                knobs.append(parameters[key])
            level_key = prefix + "Volume"
            if engine.role == "processor":
                parameters[level_key] = replace(parameters[level_key], label="Dry / Wet")
            level = parameters[level_key]
            path_active = engine.role not in {"external", "reserved"} and level.value > 0
            if engine.role == "processor":
                path_active = path_active and state.values["Osc1_Volume"] > 0
            slots.append(
                OscillatorSlot(
                    slot,
                    type_key,
                    engine,
                    tuple(
                        choice
                        for choice in self._engine_domains[slot]
                        if choice.role not in {"reserved", "external"}
                    ),
                    parameters[coarse_key],
                    parameters[fine_key],
                    level,
                    self._coarse_values,
                    self._fine_values,
                    tuple(knobs),
                    path_active,
                )
            )
        return tuple(slots)

    def render(
        self,
        preset: Path,
        midi: Path | MidiPhrase | None = None,
        *,
        edits: Mapping[str, float] | None = None,
    ) -> RenderedPhrase:
        return self._render(preset, midi, edits or {}, reopen=False)

    def render_candidate(
        self,
        preset: Path,
        midi: Path | MidiPhrase | None = None,
        *,
        edits: Mapping[str, float] | None = None,
    ) -> RenderedPhrase:
        """Render the exact candidate bytes in a newly opened instance."""
        return self._render(preset, midi, edits or {}, reopen=True)

    def _render(
        self,
        preset: Path,
        midi: Path | MidiPhrase | None,
        edits: Mapping[str, float],
        *,
        reopen: bool,
    ) -> RenderedPhrase:
        phrase = read_midi(midi) if isinstance(midi, Path) else midi or self.midi_info
        if phrase is None:
            raise ValueError("A MIDI phrase is required for a MiniFreak render")
        config = self.config
        duration = phrase.duration_seconds + config.tail_seconds
        with _HOST_LOCK:
            plugin = self._load(preset, edits)
            vst = bytes(plugin.preset_data)
            state = Preset.parse(unwrap_vstpreset(vst))
            if reopen:
                del plugin
                plugin = self._load(vst, {})
                restored = snapshot(plugin)
                _unchanged_settings(state, restored, {})
                verify_changes(plugin, dict(edits))
                state = restored
            audio = np.asarray(
                plugin(
                    list(phrase.events),
                    duration=duration,
                    sample_rate=config.sample_rate,
                    num_channels=2,
                    buffer_size=config.buffer_size,
                    reset=True,
                ),
                dtype=np.float32,
            )
            del plugin
        expected = int(duration * config.sample_rate)
        if audio.ndim != 2 or audio.shape[0] != 2 or abs(audio.shape[1] - expected) > 1:
            raise RuntimeError(f"Unexpected MiniFreak render shape {audio.shape}")
        if not audio.size or not np.isfinite(audio).all():
            raise RuntimeError("MiniFreak produced missing or non-finite audio")
        if float(np.max(np.abs(audio))) < 1e-7:
            raise SilentRenderError("MiniFreak rendered silence from the supplied MIDI")
        return RenderedPhrase(audio, config.sample_rate, vst, state.values, self.plugin_version)

    def render_preset(self, path: Path, output_wav: Path) -> RenderedPhrase:
        rendered = self.render(path)
        write_raw_wav(output_wav, rendered.audio, rendered.sample_rate)
        return rendered

    def export_preset(
        self, source: Path, edits: Mapping[str, float], output_preset: Path
    ) -> dict[str, float]:
        if output_preset.suffix.lower() not in {".vstpreset", ".mnfx"}:
            raise ValueError("Expected a .vstpreset or .mnfx output")
        with _HOST_LOCK:
            plugin = self._load(source, edits)
            vst = bytes(plugin.preset_data)
            state = Preset.parse(unwrap_vstpreset(vst))
            del plugin
            if output_preset.suffix.lower() == ".mnfx":
                write_mnfx(output_preset, state)
            else:
                with output_preset.open("xb") as handle:
                    handle.write(vst)
            try:
                reloaded = self._load(output_preset, {})
                _unchanged_settings(state, snapshot(reloaded), {})
                verify_changes(reloaded, dict(edits))
                del reloaded
            except (RuntimeError, OSError, ValueError):
                output_preset.unlink()
                raise
        return state.values
