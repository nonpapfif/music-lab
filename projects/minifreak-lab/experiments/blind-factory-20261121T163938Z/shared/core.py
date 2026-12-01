"""Render and validate MiniFreak V patches with fixed host and MIDI settings."""

import hashlib
import json
import math
import os
import struct
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from pedalboard import load_plugin

from match_midi import read_midi
from presets import PLUGIN, Preset, unwrap_vstpreset, wrap_vstpreset

ROOT = Path(__file__).resolve().parents[1]
INIT_ORIGINAL = Path("/Library/Arturia/Presets/MiniFreak V/Factory/Factory/Default")
INIT = ROOT / "shared/init.native"
INIT_DIGEST = "23ae534a058b0691e83d7c2744aa02e89901d92fb7ddbb2e9fe7f5f35507c09c"
RATE = 48000
BUFFER = 512
TAIL = 1.25
MIN_PEAK = 1e-7


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def atomic_bytes(path, data):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_json(path, value):
    atomic_bytes(path, (json.dumps(value, allow_nan=False, indent=2) + "\n").encode())


def read_json(path):
    return json.loads(path.read_bytes())


def wav_bytes(audio):
    """Build stereo float PCM with no user data or identifying metadata."""
    if audio.ndim != 2 or audio.shape[0] != 2 or not np.isfinite(audio).all():
        raise ValueError("Expected finite, channel-first stereo audio")
    payload = np.asarray(audio.T, dtype="<f4", order="C").tobytes()
    fmt = struct.pack("<HHIIHH", 3, 2, RATE, RATE * 8, 8, 32)
    return (
        struct.pack("<4sI4s4sI", b"RIFF", len(payload) + 36, b"WAVE", b"fmt ", 16)
        + fmt + struct.pack("<4sI", b"data", len(payload)) + payload
    )


def vlq(value):
    if not 0 <= value < 0x10000000:
        raise ValueError("Invalid MIDI delta")
    result = [value & 127]
    while value := value >> 7:
        result.append(128 | (value & 127))
    return bytes(reversed(result))


def midi_bytes(notes, duration_ms):
    events = []
    for pitch, start, end, velocity in notes:
        events.extend(((start, bytes((0x90, pitch, velocity))), (end, bytes((0x80, pitch, 0)))))
    track = bytearray(b"\x00\xff\x51\x03\x07\xa1\x20")
    previous = 0
    for onset, message in sorted(events):
        track += vlq(onset - previous) + message
        previous = onset
    track += vlq(duration_ms - previous) + b"\xff\x2f\x00"
    header = struct.pack(">4sIHHH", b"MThd", 6, 0, 1, 500)
    return header + struct.pack(">4sI", b"MTrk", len(track)) + track


def raw_plugin():
    plugin = load_plugin(str(PLUGIN))
    if plugin.name != "MiniFreak V" or not plugin.is_instrument:
        raise RuntimeError("Expected the installed MiniFreak V instrument")
    return plugin


def plugin_state(plugin):
    return Preset.parse(unwrap_vstpreset(plugin.preset_data))


def apply_vst(plugin, data):
    plugin.preset_data = data
    plugin.raw_state = plugin.raw_state


def native_data(path):
    data = path.read_bytes()
    return unwrap_vstpreset(data) if data.startswith(b"VST3") else data


def current_init(plugin):
    raw = INIT.read_bytes()
    if digest(raw) != INIT_DIGEST:
        raise ValueError("Vetted Init digest changed")
    wanted = Preset.parse(raw)
    apply_vst(plugin, wrap_vstpreset(wanted.data, plugin.preset_data))
    state = plugin_state(plugin)
    version_migrations = {
        "AudioInput_Gain": 0.125, "FX2_Type": 1 / 3, "FX3_Type": 0.25,
        "Preset_Volume": 3 / 7,
    }
    wrong = [key for key, value in wanted.values.items()
             if key != "HardwareMappingChanged" and not math.isclose(
                 state.values.get(key, -10), version_migrations.get(key, value), abs_tol=2e-4)]
    if wanted.name != state.name or wrong or "HardwareMappingChanged" in state.values:
        raise RuntimeError("Vetted Init did not load")
    return state


def render(plugin, midi):
    audio = np.asarray(
        plugin(list(midi.events), duration=midi.duration_seconds + TAIL, sample_rate=RATE,
               buffer_size=BUFFER, num_channels=2, reset=True),
        dtype=np.float32,
    )
    expected = (2, round((midi.duration_seconds + TAIL) * RATE))
    if audio.shape != expected or not np.isfinite(audio).all():
        raise RuntimeError("VST returned an invalid render")
    return audio


def float_wav(path, audio):
    atomic_bytes(path, wav_bytes(audio))


def export_mnfx(path, data):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as pack:
        pack.writestr("Reconstruction", unwrap_vstpreset(data))
    os.replace(temporary, path)


def same_state(actual, expected):
    for key, before in expected.values.items():
        if key.startswith(("Macro1_TotalValue", "Macro2_TotalValue")):
            continue
        if not math.isclose(actual.values.get(key, -10), before, abs_tol=0.0002):
            return False
    return True


def public_midi():
    return Path(__file__).with_name("public.mid").read_bytes()


def load_midi(path):
    return read_midi(path)
