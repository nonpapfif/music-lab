"""Offline MIDI-controlled patches on independent VST3 synth engines."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import struct
import wave
from pathlib import Path
from typing import Any

import numpy as np
from pedalboard import load_plugin  # type: ignore[attr-defined]

RATE = 44100


def sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def vlq(value: int) -> bytes:
    parts = [value & 127]
    while value > 127:
        value >>= 7
        parts.append(128 | (value & 127))
    return bytes(parts[::-1])


def performance(seed: int, kind: str) -> list[tuple[bytes, float]]:
    rng = random.Random(seed)
    center = 43 if kind == "bass" else 65
    events = []
    start = 0.31
    for i in range(17):
        pitch = center + rng.choice((-12, -7, -5, 0, 2, 4, 7, 12))
        duration = rng.choice((0.19, 0.33, 0.55, 0.83))
        if kind == "pad":
            duration += 0.35
        notes = [pitch]
        if kind in ("pad", "keys") and i % 3 == 2:
            notes += [pitch + 4, pitch + rng.choice((7, 12))]
        for p in notes:
            events += [
                (bytes((0x90, p, rng.randrange(72, 112))), start),
                (bytes((0x80, p, 0)), start + duration),
            ]
        start += duration + (-0.09 if kind == "glide" else rng.choice((0.05, 0.14, 0.28)))
    return sorted(((msg, round(t, 3)) for msg, t in events), key=lambda e: (e[1], e[0]))


def write_midi(path: Path, events: list[tuple[bytes, float]]) -> None:
    data = b"\x00\xff\x51\x03\x07\xa1\x20"
    prev = 0
    for message, time in events:
        tick = round(time * 1000)
        data += vlq(tick - prev) + message
        prev = tick
    data += b"\x00\xff\x2f\x00"
    path.write_bytes(
        b"MThd" + struct.pack(">IHHH", 6, 0, 1, 500) + b"MTrk" + struct.pack(">I", len(data)) + data
    )


def edits(engine: str, kind: str, seed: int) -> dict[str, float]:
    rng = random.Random(seed)
    if engine == "surge":
        d = {
            "a_osc_1_shape": rng.uniform(0.12, 0.87),
            "a_osc_1_sub_mix": rng.uniform(0.1, 0.6) if kind == "bass" else 0.0,
            "a_amp_eg_attack": rng.uniform(0.51, 0.69) if kind == "pad" else rng.uniform(0, 0.23),
            "a_amp_eg_release": rng.uniform(0.44, 0.67)
            if kind == "pad"
            else rng.uniform(0.12, 0.37),
            "a_amp_eg_sustain": rng.uniform(0.10, 0.55)
            if kind == "keys"
            else rng.uniform(0.65, 0.98),
            "a_osc_2_shape": rng.uniform(0.1, 0.9),
        }
        if kind in ("layer", "bass"):
            d.update(
                a_osc_2_mute=0.0,
                a_osc_2_volume=rng.uniform(0.45, 0.85),
                a_osc_2_octave=1 / 3 if kind == "bass" else 2 / 3,
            )
        if kind == "detune":
            d.update(
                a_osc_1_unison_voices=rng.choice((0.14, 0.21, 0.28)),
                a_osc_1_unison_detune=rng.uniform(0.20, 0.52),
            )
        if kind == "glide":
            d.update(a_play_mode=0.2, a_portamento=rng.uniform(0.45, 0.66))
        return d
    d = {"algorithm": rng.choice((0.0, 0.15, 0.44, 0.68, 1.0)), "feedback": rng.uniform(0.1, 0.75)}
    for op in range(1, 7):
        d[f"op{op}_output_level"] = rng.uniform(0.63, 0.94)
        d[f"op{op}_frequency_coarse"] = rng.choice((1, 1, 2, 3, 4)) / 31
        d[f"op{op}_eg_rate1"] = (
            rng.uniform(0.39, 0.60) if kind == "pad" else rng.uniform(0.81, 0.99)
        )
        d[f"op{op}_eg_rate4"] = (
            rng.uniform(0.40, 0.62) if kind == "pad" else rng.uniform(0.72, 0.98)
        )
        if kind == "detune":
            d[f"op{op}_detune"] = rng.uniform(0.1, 0.9)
        if kind == "layer" and op % 2 == 0:
            d[f"op{op}_frequency_coarse"] = 2 / 31
    # The FM engine MIDI glide case does not assume the plugin exposes portamento.
    if kind == "glide":
        d["mono_mode"] = 1.0
    return d


def render(
    plugin: Path,
    engine: str,
    split: str,
    output: Path,
    human: Path | None = None,
    seed_offset: int = 0,
) -> None:
    output.mkdir(parents=True, exist_ok=False)
    instrument: Any = load_plugin(str(plugin))
    initial = instrument.raw_state
    rows: list[dict[str, Any]] = []
    performances = json.loads(human.read_text()) if human is not None else None
    if performances is not None and any(r["split"] != split for r in performances):
        raise ValueError("Human performance manifest split mismatch")
    for i in range(len(performances) if performances is not None else 18):
        kind = ("lead", "pad", "bass", "keys", "layer", "detune", "glide")[i % 7]
        seed = (10000 if split == "test" else 3000) + i + (1000 if engine == "dexed" else 0)
        seed += seed_offset
        ident = (
            f"{engine}-{split}-{i:02d}"
            if not seed_offset
            else f"{engine}-{split}-{seed_offset}-{i:02d}"
        )
        source_midi = None
        if performances is not None:
            kind = "bass"
            seed += 20000
            ident = f"{engine}-{split}-human-bass-{i:02d}"
            source_midi = performances[i]
        instrument.raw_state = initial
        settings = edits(engine, kind, seed)
        for name, raw in settings.items():
            instrument.parameters[name].raw_value = raw
        readback = {name: instrument.parameters[name].raw_value for name in settings}
        print(ident, readback, flush=True)
        state = output / (ident + ".state")
        state.write_bytes(instrument.raw_state)
        midi = output / (ident + ".mid")
        if source_midi is None:
            events = performance(seed + 99, kind)
        else:
            events = []
            for n in source_midi["reference"]:
                events.extend(
                    [
                        (bytes((0x90, n["pitch"], 90)), round(n["start"], 3)),
                        (bytes((0x80, n["pitch"], 0)), round(n["end"], 3)),
                    ]
                )
            events.sort(key=lambda e: (e[1], e[0]))
        write_midi(midi, events)
        x = instrument(
            events, duration=events[-1][1] + 1.3, sample_rate=RATE, num_channels=2, reset=True
        )
        peak = float(np.max(np.abs(x)))
        if not np.isfinite(peak) or peak < 1e-5:
            raise ValueError(f"Invalid render {ident}: {peak}")
        source = output / (ident + ".wav")
        with wave.open(str(source), "wb") as handle:
            handle.setnchannels(2)
            handle.setsampwidth(2)
            handle.setframerate(RATE)
            handle.writeframes((x.T / peak * 24500).astype("<i2").tobytes())
        rows.append(
            {
                "id": ident,
                "group": ident,
                "split": split,
                "condition": f"{engine}-clean",
                "family": kind,
                "source": str(source),
                "source_sha256": sha(source),
                "label": str(midi),
                "label_sha256": sha(midi),
                "state": str(state),
                "state_sha256": sha(state),
                "requested": settings,
                "readback": readback,
                "engine": engine,
                "seed": seed,
                "peak": peak,
            }
        )
        if source_midi is not None:
            rows[-1].update(
                group=source_midi["group"],
                condition=f"{engine}-human-bass",
                human_performance=source_midi,
            )
        (output / "manifest.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plugin", type=Path)
    parser.add_argument("engine", choices=("surge", "dexed"))
    parser.add_argument("split", choices=("tune", "test"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--human-reference", type=Path)
    parser.add_argument("--seed-offset", type=int, default=0)
    args = parser.parse_args()
    render(
        args.plugin, args.engine, args.split, args.output, args.human_reference, args.seed_offset
    )
