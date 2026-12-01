"""Load, verify, and audition dry single-oscillator patches in MiniFreak V."""

import hashlib
import json
import math
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pedalboard import load_plugin
from pedalboard.io import AudioFile

MINIFREAK_LAB = Path("/Users/elsholtzia/Music/tone/minifreak")
sys.path.insert(0, str(MINIFREAK_LAB))

from minifreak_lab.audio import snapshot, verify_changes
from minifreak_lab.match_render import MiniFreakRenderer
from minifreak_lab.presets import (
    LIBRARY,
    PLUGIN,
    RESOURCES,
    read_preset,
    wrap_vstpreset,
)

SAMPLE_RATE = 48000
BUFFER_SIZE = 512
NOTES = ((60, 0.15, 1.65),)
VELOCITY = 90
DURATION = 2.0
KNOB_BOUNDS = (0.0, 1.0)
ENGINES = (
    "Basic Waves",
    "SuperWave",
    "Harmo",
    "KarplusStr",
    "VAnalog",
    "Waveshaper",
    "Two Op. FM",
    "Formant",
    "Speech",
    "Modal",
    "Noise",
    "Bass",
    "SawX",
    "Harm",
    "Wavetable",
    "Sample",
    "Cloud Grains",
    "Hit Grains",
    "Frozen",
    "Skan",
    "Particle",
    "Lick",
    "Raster",
)
KNOB_KEYS = ("Osc1_Param1", "Osc1_Param2", "Osc1_Param3")
VST_KNOB_KEYS = ("osc1_wave", "osc1_timbre", "osc1_shape")
EVENTS = [
    event
    for midi, start, end in NOTES
    for event in ((bytes((0x90, midi, VELOCITY)), start), (bytes((0x80, midi, 0)), end))
]
FACTORY_SOURCE = LIBRARY / "Factory/Factory/Default"
FACTORY_SHA256 = "23ae534a058b0691e83d7c2744aa02e89901d92fb7ddbb2e9fe7f5f35507c09c"
SAMPLE_ROOT = LIBRARY.parent.parent / "Samples/MiniFreak V"
SAMPLE_PATH = "Factory/Samples/Factory/KEY Malloctav.raw12b"
WAVETABLE_PATH = "Factory/WT/Factory/Basic Waves.raw"
FIXED = {
    "Osc1_Volume": 1.0,
    "Osc1_CoarseTune": 0.5,
    "Osc1_FineTune": 0.5,
    "Osc1_Opt1": 0.0,
    "Osc1_Opt2": 0.0,
    "Osc1_Opt3": 0.0,
    "Osc2_Type": 0.0,
    "Osc2_Volume": 0.0,
    "Osc2_CoarseTune": 0.5,
    "Osc2_FineTune": 0.5,
    "Osc_Glide": 0.0,
    "Osc_Freerun": 0.0,
    "Osc_Mixer_NonLinearity": 0.0,
    "Master_Tune": 0.5,
    "Vcf_Type": 0.0,
    "Vcf_Cutoff": 1.0,
    "Vcf_Resonance": 0.0,
    "Vcf_EnvAmount": 0.5,
    "Vca_Mod": 0.0,
    "Env_Attack": 0.0,
    "Env_Decay": 0.50001526,
    "Env_Sustain": 1.0,
    "Env_Release": 0.0,
    "VeloMod_VCA": 0.0,
    "VeloMod_Env": 0.0,
    "VeloMod_EnvAmount": 0.0,
    "VeloMod_Time": 0.0,
    "MiniFreakVCF_NoiseOn": 0.0,
    "NoiseOn": 0.0,
    "FX1_Enable": 0.0,
    "FX2_Enable": 0.0,
    "FX3_Enable": 0.0,
    "Kbd_Chord_En": 0.0,
    "Gen_UnisonOn": 0.0,
    "Vibrato_On": 0.0,
    "Vibrato_Amount_Global": 0.0,
    "Macro1_Value": 0.0,
    "Macro2_Value": 0.0,
    "Arp_Mode": 0.0,
    "Seq_Mode": 0.0,
}

Audio = NDArray[np.float32]


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def write_bytes(path: Path, data: bytes) -> None:
    with path.open("xb") as handle:
        handle.write(data)


def write_wav(path: Path, audio: Audio) -> None:
    """Write stereo IEEE float WAV with only the format and audio chunks."""
    if audio.ndim != 2 or audio.shape[0] != 2 or not np.isfinite(audio).all():
        raise ValueError("Expected finite channel-first stereo audio")
    payload = np.asarray(audio.T, dtype="<f4", order="C").tobytes()
    fmt = struct.pack("<HHIIHH", 3, 2, SAMPLE_RATE, SAMPLE_RATE * 8, 8, 32)
    write_bytes(
        path,
        struct.pack("<4sI4s4sI", b"RIFF", len(payload) + 36, b"WAVE", b"fmt ", len(fmt))
        + fmt
        + struct.pack("<4sI", b"data", len(payload))
        + payload,
    )


def read_wav(path: Path) -> Audio:
    with AudioFile(str(path)) as wav:
        if wav.samplerate != SAMPLE_RATE or wav.num_channels != 2:
            raise ValueError("Expected stereo 48 kHz audio")
        audio = np.asarray(wav.read(wav.frames), dtype=np.float32)
    if (
        audio.shape != (2, round(DURATION * SAMPLE_RATE))
        or not np.isfinite(audio).all()
    ):
        raise ValueError("Invalid reference audio length or samples")
    return audio


def validate_patch(engine: str, knobs: Any) -> tuple[float, float, float]:
    if engine not in ENGINES:
        raise ValueError("Engine is outside the scored oscillator domain")
    if len(knobs) != 3:
        raise ValueError("Exactly three oscillator controls are required")
    low, high = KNOB_BOUNDS
    if any(
        not isinstance(k, (int, float, np.integer, np.floating))
        or isinstance(k, (bool, np.bool_))
        or not low <= k <= high
        for k in knobs
    ):
        raise ValueError(
            "Oscillator controls must be finite numbers within the frozen domain"
        )
    return float(knobs[0]), float(knobs[1]), float(knobs[2])


class DryHost:
    """Reuse one VST instance for training, and reopen exact preset bytes for evaluation."""

    def __init__(self) -> None:
        if sha256(FACTORY_SOURCE) != FACTORY_SHA256:
            raise ValueError("Installed MiniFreak factory Default state has changed")
        self.source = read_preset(FACTORY_SOURCE)
        renderer = MiniFreakRenderer()
        self.plugin_identity = renderer.plugin_identity
        inspection = renderer.inspect(FACTORY_SOURCE)
        self.engines = {
            choice.label: choice
            for choice in inspection.oscillators[0].engines
            if choice.role == "source"
        }
        self.labels = self._labels()
        self.fixed = {
            **FIXED,
            **{
                key: 0.5
                for key in self.source.values
                if key.startswith(
                    ("Mx_Dot_", "Mx_AssignDot_", "Macro1_Amount_", "Macro2_Amount_")
                )
            },
        }
        self.plugin = self._plugin()
        self._set_state(
            self.plugin, wrap_vstpreset(self.source.data, self.plugin.preset_data)
        )
        current = snapshot(self.plugin)
        baseline = current.change(self.fixed, name="Dry OSC1")
        self.template = bytes(self.plugin.preset_data)
        self._set_state(self.plugin, wrap_vstpreset(baseline.data, self.template))
        self.base = snapshot(self.plugin)
        self.verify_state(
            self.plugin, "Basic Waves", [self.base.values[k] for k in KNOB_KEYS]
        )

    def _labels(self) -> dict[str, tuple[str, str, str]]:
        synth = ET.parse(RESOURCES / "screens/synth.xml")
        by_knob = [
            synth.findall(f".//discrete_param_converter[@title='{key} text']/child")
            for key in KNOB_KEYS
        ]
        return {
            name: tuple(labels[engine.id].attrib["string"] for labels in by_knob)
            for name, engine in self.engines.items()
        }

    @staticmethod
    def _plugin() -> Any:
        plugin = load_plugin(str(PLUGIN))
        if plugin.name != "MiniFreak V" or not plugin.is_instrument:
            raise RuntimeError("Expected the installed MiniFreak V instrument")
        return plugin

    @staticmethod
    def _set_state(plugin: Any, preset: bytes) -> None:
        plugin.preset_data = preset
        plugin.raw_state = plugin.raw_state

    def configuration(self) -> dict[str, Any]:
        return {
            "factory_source": str(FACTORY_SOURCE),
            "factory_sha256": FACTORY_SHA256,
            "dry_template_native_sha256": hashlib.sha256(self.base.data).hexdigest(),
            "plugin_identity": self.plugin_identity,
            "dsp_library_sha256": sha256(RESOURCES / "libminifreakvProcessor.dylib"),
            "vst_params_sha256": sha256(RESOURCES / "minifreak_vst_params.xml"),
            "gui_synth_sha256": sha256(RESOURCES / "screens/synth.xml"),
            "factory_assets": {
                asset: sha256(SAMPLE_ROOT / asset)
                for asset in (SAMPLE_PATH, WAVETABLE_PATH)
            },
            "knob_bounds": list(KNOB_BOUNDS),
            "engines": {
                name: {
                    "processor_id": self.engines[name].id,
                    "normalized_type": self.engines[name].value,
                    "knob_labels": list(self.labels[name]),
                }
                for name in ENGINES
            },
            "knob_state_keys": list(KNOB_KEYS),
            "fixed_state": self.fixed,
            "phrase": {
                "notes_midi_on_off": [list(entry) for entry in NOTES],
                "velocity": VELOCITY,
                "duration_seconds": DURATION,
                "sample_rate_hz": SAMPLE_RATE,
                "buffer_samples": BUFFER_SIZE,
            },
        }

    def edits(self, engine: str, knobs: tuple[float, float, float]) -> dict[str, float]:
        return {
            "Osc1_Type": self.engines[engine].value,
            **dict(zip(KNOB_KEYS, knobs, strict=True)),
        }

    def verify_state(self, plugin: Any, engine: str, knobs: Any) -> dict[str, float]:
        if plugin.parameters["osc2_type"].string_value != "Basic Waves":
            raise RuntimeError("OSC2 must be a muted parallel source")
        expected = self.edits(engine, knobs)
        verify_changes(plugin, {**self.fixed, **expected})
        actual = snapshot(plugin)
        return {key: actual.values[key] for key in expected}

    @staticmethod
    def _verify_controls(
        plugin: Any, engine: str, knobs: tuple[float, float, float]
    ) -> None:
        if plugin.parameters["osc1_type"].string_value != engine:
            raise RuntimeError("VST controller returned an unexpected OSC1 engine")
        for key, value in zip(VST_KNOB_KEYS, knobs, strict=True):
            if not math.isclose(plugin.parameters[key].raw_value, value, abs_tol=2e-6):
                raise RuntimeError(
                    "VST controller returned an unexpected OSC1 knob value"
                )

    def preset_bytes(self, engine: str, knobs: Any) -> bytes:
        values = validate_patch(engine, knobs)
        data = self.base.change(self.edits(engine, values)).data
        return wrap_vstpreset(data, self.template)

    @staticmethod
    def _render_audio(plugin: Any) -> Audio:
        result = plugin(
            EVENTS,
            duration=DURATION,
            sample_rate=SAMPLE_RATE,
            buffer_size=BUFFER_SIZE,
            num_channels=2,
            reset=True,
        )
        audio = np.asarray(result, dtype=np.float32)
        if (
            audio.shape != (2, round(DURATION * SAMPLE_RATE))
            or not np.isfinite(audio).all()
        ):
            raise RuntimeError("MiniFreak returned invalid audio")
        return audio

    def render(self, engine: str, knobs: Any) -> Audio:
        values = validate_patch(engine, knobs)
        self._set_state(self.plugin, self.preset_bytes(engine, values))
        self._verify_controls(self.plugin, engine, values)
        return self._render_audio(self.plugin)

    def render_fresh(
        self, engine: str, knobs: Any, data: bytes
    ) -> tuple[Audio, dict[str, float]]:
        values = validate_patch(engine, knobs)
        if data != self.preset_bytes(engine, values):
            raise ValueError(
                "Preset bytes differ from the expected reconstructed dry patch"
            )
        plugin = self._plugin()
        self._set_state(plugin, data)
        self._verify_controls(plugin, engine, values)
        state = self.verify_state(plugin, engine, values)
        return self._render_audio(plugin), state

    def render_silence_control(self) -> Audio:
        plugin = self._plugin()
        muted = self.base.change({"Osc1_Volume": 0.0})
        self._set_state(plugin, wrap_vstpreset(muted.data, self.template))
        verify_changes(plugin, {"Osc1_Volume": 0.0, "Osc2_Volume": 0.0})
        return self._render_audio(plugin)
