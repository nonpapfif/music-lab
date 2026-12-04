"""Render newly generated synth performances without using a training corpus."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import random
import struct
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np

RATE = 44100
SECONDS = 12
FRAMES = RATE * SECONDS
SEED = "20261204/synth-panel/ctx_9cc95839606c"
CLASSES = ("lead", "pad", "pluck", "bass", "keys")
ENGINES = ("surge", "dexed", "timgm", "minifreak")
GM = {"lead": (80, 81), "pad": (89, 91), "pluck": (107, 108), "bass": (38, 39), "keys": (4, 5)}
MINIFREAK = {
    "lead": ("Daft Lead", "Powa Lead"),
    "pad": ("Geiz Pad", "Type Pad"),
    "pluck": ("Crusty Pluck", "Sharp Petals"),
    "bass": ("Bass Bite", "Crush Bass"),
    "keys": ("Digital EP", "Freaklitzer"),
}


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path: Path, data: Any) -> None:
    with path.open("x") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")


def performance(ident: str, kind: str) -> tuple[list[dict[str, Any]], int, int]:
    rng = random.Random(f"{SEED}/{ident}")
    tonic = rng.randrange(12)
    bpm = rng.randrange(88, 151)
    beat = 60 / bpm
    center = (36 if kind == "bass" else 60) + tonic
    scale = (0, 2, 3, 5, 7, 8, 10) if rng.random() < 0.5 else (0, 2, 4, 5, 7, 9, 11)
    start = 0.5
    notes: list[dict[str, Any]] = []
    root = center
    index = rng.randrange(len(scale))
    while start < 9.5:
        if rng.random() < 0.8:
            index = (index + rng.choice((-2, -1, 0, 1, 2))) % len(scale)
            root = center + scale[index]
        if kind == "pad":
            interval = rng.choice((2, 3, 4)) * beat
            length = interval * rng.uniform(0.74, 0.92)
        else:
            interval = rng.choice((0.5, 0.75, 1, 1.5, 2)) * beat
            length = interval * rng.uniform(0.48, 0.91)
            if kind == "pluck":
                length = min(length, rng.uniform(0.12, 0.32))
        pitches = [root]
        if kind in {"pad", "keys", "pluck"} and rng.random() < (0.95 if kind == "pad" else 0.5):
            pitches += [center + scale[(index + n) % 7] + 12 * ((index + n) // 7) for n in (2, 4)]
        for pitch in pitches:
            onset = round(start + rng.uniform(0, 0.012), 3)
            end = round(min(10.3, onset + length), 3)
            notes.append(
                {"start": onset, "end": end, "pitch": pitch, "velocity": rng.randrange(62, 116)}
            )
        start += interval + rng.uniform(-0.013, 0.013)
    return sorted(notes, key=lambda n: (n["start"], n["pitch"])), tonic, bpm


def events(notes: list[dict[str, Any]]) -> list[tuple[bytes, float]]:
    pairs = []
    for note in notes:
        pairs.extend(
            [
                (bytes((0x90, note["pitch"], note["velocity"])), note["start"]),
                (bytes((0x80, note["pitch"], 0)), note["end"]),
            ]
        )
    return sorted(pairs, key=lambda pair: (pair[1], pair[0]))


def vlq(value: int) -> bytes:
    parts = [value & 127]
    while value > 127:
        value >>= 7
        parts.append(128 | (value & 127))
    return bytes(reversed(parts))


def write_midi(path: Path, notes: list[dict[str, Any]]) -> None:
    data = b"\x00\xff\x51\x03\x07\xa1\x20"
    previous = 0
    for message, time in events(notes):
        tick = round(time * 1000)
        data += vlq(tick - previous) + message
        previous = tick
    data += b"\x00\xff\x2f\x00"
    path.write_bytes(
        b"MThd" + struct.pack(">IHHH", 6, 0, 1, 500) + b"MTrk" + struct.pack(">I", len(data)) + data
    )


def write_audio(path: Path, audio: np.ndarray) -> None:
    if audio.shape != (FRAMES, 2) or not np.isfinite(audio).all():
        raise ValueError(f"Invalid rendered sample clock or non-finite samples: {path}")
    with wave.open(str(path), "wb") as handle:
        handle.setparams((2, 2, RATE, 0, "NONE", "not compressed"))
        handle.writeframes(np.round(audio * 32767).astype("<i2").tobytes())


def soundfont(renderer: Path, bank: Path, program: int, notes: list[dict[str, Any]]) -> np.ndarray:
    messages = [(round(time * RATE), msg[1], msg[2]) for msg, time in events(notes)] + [
        (FRAMES, -1, 0)
    ]
    data = "".join(f"{frame} {pitch} {velocity}\n" for frame, pitch, velocity in messages)
    raw = subprocess.check_output([str(renderer), str(bank), str(program)], input=data.encode())
    return np.repeat(np.frombuffer(raw, dtype="<i2")[:, None] / 32768, 2, axis=1)


def surge_recipe(kind: str, variant: int) -> dict[str, float]:
    attack, decay, sustain, release = {
        "lead": (0.10, 0.42, 0.78, 0.29),
        "pad": (0.60, 0.56, 0.90, 0.54),
        "pluck": (0.03, 0.34, 0.02, 0.25),
        "bass": (0.04, 0.37, 0.72, 0.19),
        "keys": (0.14, 0.49, 0.35, 0.37),
    }[kind]
    return {
        "a_osc_1_shape": (0.25, 0.74)[variant],
        "a_osc_1_sub_mix": 0.37 if kind == "bass" and variant else 0,
        "a_filter_1_cutoff": (0.55, 0.75)[variant],
        "a_filter_1_resonance": (0.16, 0.37)[variant],
        "a_amp_eg_attack": attack,
        "a_amp_eg_decay": decay,
        "a_amp_eg_sustain": sustain,
        "a_amp_eg_release": release,
    }


def dexed_recipe(kind: str, variant: int) -> dict[str, float]:
    attack, decay, sustain, release = {
        "lead": (95, 55, 92, 80),
        "pad": (55, 68, 90, 55),
        "pluck": (98, 77, 0, 88),
        "bass": (98, 70, 78, 86),
        "keys": (95, 65, 36, 78),
    }[kind]
    settings = {"algorithm": (4, 17)[variant] / 31, "feedback": (2, 5)[variant] / 7}
    for op in range(1, 7):
        ratios = (1, 2, 1, 3, 1, 2) if variant == 0 else (1, 3, 1, 4, 1, 2)
        settings.update(
            {
                f"op{op}_frequency_coarse": ratios[op - 1] / 31,
                f"op{op}_frequency_fine": 0.0,
                f"op{op}_mode": 0.0,
                f"op{op}_output_level": (88 if op % 2 else 74) / 99,
                f"op{op}_eg_rate1": attack / 99,
                f"op{op}_eg_rate2": decay / 99,
                f"op{op}_eg_rate3": decay / 99,
                f"op{op}_eg_rate4": release / 99,
                f"op{op}_eg_level1": 1.0,
                f"op{op}_eg_level2": max(sustain, 55) / 99,
                f"op{op}_eg_level3": sustain / 99,
                f"op{op}_eg_level4": 0.0,
                f"op{op}_key_velocity": 3 / 7,
            }
        )
    return settings


def make_patch(
    config: dict[str, Any], engine: str, kind: str, variant: int, folder: Path
) -> tuple[Any, dict[str, Any]]:
    if engine == "timgm":
        return None, {"program": GM[kind][variant]}
    pedalboard = importlib.import_module("pedalboard")
    plugin_path = Path(config[engine])
    if engine == "minifreak":
        sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tone"))
        native = importlib.import_module("minifreak_lab.audio")
        presets = importlib.import_module("minifreak_lab.presets")
        preset = Path(config["minifreak_factory"]) / MINIFREAK[kind][variant]
        plugin = native.load_native(presets.read_preset(preset), plugin_path)
        identity: dict[str, Any] = {"name": preset.name, "preset_sha256": digest(preset)}
    else:
        plugin = pedalboard.load_plugin(str(plugin_path))
        settings = surge_recipe(kind, variant) if engine == "surge" else dexed_recipe(kind, variant)
        for name, value in settings.items():
            plugin.parameters[name].raw_value = value
        identity = {
            "requested": settings,
            "readback": {name: plugin.parameters[name].raw_value for name in settings},
        }
    path = folder / "patch.state"
    path.write_bytes(plugin.raw_state)
    return plugin, {**identity, "state": str(path), "state_sha256": digest(path)}


def render_engine(root: Path, config: dict[str, Any], engine: str) -> None:
    output = root / engine
    output.mkdir()
    rows = []
    for kind in CLASSES:
        for variant in range(2):
            patch = f"{engine}-{kind}-{variant}"
            folder = output / patch
            folder.mkdir()
            plugin, identity = make_patch(config, engine, kind, variant, folder)
            initial = plugin.raw_state if plugin is not None else b""
            for rep in range(2):
                ident = f"{patch}-{rep}"
                reference, tonic, bpm = performance(ident, kind)
                if plugin is None:
                    audio = soundfont(
                        Path(config["renderer"]),
                        Path(config["bank"]),
                        identity["program"],
                        reference,
                    )
                else:
                    plugin.raw_state = initial
                    audio = plugin(
                        events(reference),
                        duration=SECONDS,
                        sample_rate=RATE,
                        num_channels=2,
                        buffer_size=512,
                        reset=True,
                    ).T
                peak = float(np.max(np.abs(audio)))
                if not np.isfinite(audio).all() or peak < 1e-5:
                    raise ValueError(f"Silent or invalid render: {ident}")
                source, label = folder / f"{ident}.wav", folder / f"{ident}.mid"
                write_audio(source, audio * (0.8 / peak))
                write_midi(label, reference)
                rows.append(
                    {
                        "id": ident,
                        "engine": engine,
                        "class": kind,
                        "patch": patch,
                        "rep": rep,
                        "split": "test",
                        "condition": "clean",
                        "source": str(source),
                        "source_sha256": digest(source),
                        "label": str(label),
                        "label_sha256": digest(label),
                        "duration": SECONDS,
                        "reference": reference,
                        "tonic": tonic,
                        "bpm": bpm,
                        "state": identity,
                        "raw_peak": peak,
                        "gain": 0.8 / peak,
                    }
                )
                print(ident, peak, flush=True)
    write_json(output / "manifest.json", rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("engine", choices=ENGINES)
    args = parser.parse_args()
    render_engine(args.root, json.loads((args.root / "assets.json").read_text()), args.engine)


if __name__ == "__main__":
    main()
