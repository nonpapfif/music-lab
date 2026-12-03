"""Render independently labelled singing-voice FX examples outside the repository."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pedalboard as pb

from scripts.measure_fx import BLOCK, BYPASS, RATE

signal = importlib.import_module("scipy.signal")
wavfile = importlib.import_module("scipy.io.wavfile")

EFFECTS = ("reverb", "delay", "doubler", "chorus", "harmony", "tune", "sat", "comp", "eq")
LEAD_IN = 4.5
PULSE = 0.2
TAIL = 3.5


def hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_source(path: Path) -> np.ndarray:
    rate, x = wavfile.read(path)
    if x.ndim != 1 or x.dtype != np.int16:
        raise ValueError(f"Expected mono PCM16: {path}")
    x = signal.resample_poly(x.astype(float) / 32768, RATE, rate)
    indices = np.flatnonzero(np.abs(x) > np.max(np.abs(x)) * 0.01)
    x = x[max(0, indices[0] - RATE // 10):min(len(x), indices[-1] + RATE // 10)]
    x = x[:10 * RATE]
    x[-480:] *= np.linspace(1, 0, 480)
    x *= 0.35 / np.max(np.abs(x))
    source = np.zeros(
        int(np.ceil((len(x) + (LEAD_IN + TAIL) * RATE) / BLOCK) * BLOCK),
        dtype=np.float32,
    )
    offset = round(LEAD_IN * RATE)
    source[offset:offset + len(x)] = x
    burst = np.random.default_rng(789).normal(size=240) * np.hanning(240)
    start = round(PULSE * RATE)
    source[start:start + 240] = 0.35 * burst / max(abs(burst))
    return source


def au_settings(
    kinds: tuple[str, ...], rng: np.random.Generator
) -> tuple[dict[str, Any], dict[str, float]]:
    settings = {**BYPASS}
    truth = {effect: float(effect in kinds) for effect in EFFECTS}
    if "reverb" in kinds:
        decay, pre, mix = rng.uniform([0.15, 0.02, 0.20], [0.82, 0.42, 0.68])
        settings.update({
            "Reverb Active": 1, "Reverb Type": 0, "Reverb Amount Main": mix,
            "Reverb Decay": decay, "Reverb Pre-Delay": pre, "Reverb Low Cut": 0,
            "Reverb High Cut": 1, "Reverb Duck Active": 0,
        })
        truth.update(reverb_decay=decay, reverb_pre_ms=1 + pre * 199, reverb_mix=mix)
    if "delay" in kinds:
        time, feedback, mix = rng.uniform([0.21, 0.18, 0.23], [0.61, 0.68, 0.70])
        ping = int(rng.integers(0, 2))
        settings.update({
            "Delay Active": 1, "Delay Type": 0, "Delay Sync": 0,
            "Delay Time": time, "Delay Feedback": feedback, "Delay Amount Main": mix,
            "Delay Width": 1, "Delay Ping Pong": ping, "Delay Drive": 0,
            "Delay Modulation": 0, "Delay Duck Active": 0, "Delay Low Cut": 0,
            "Delay High Cut": 1,
        })
        truth.update(delay_time_control=time, delay_feedback=feedback, delay_mix=mix,
                     delay_ping=float(ping))
    if "doubler" in kinds:
        spread, level = rng.uniform([0.15, 0.55], [0.9, 0.82])
        settings.update({"Doubler Active": 1, "Doubler Spread": spread, "Doubler Level": level})
        truth.update(doubler_spread=spread, doubler_db=52 * level - 40)
    if "chorus" in kinds:
        depth, mix, width = rng.uniform([0.25, 0.24, 0.35], [0.85, 0.75, 1])
        settings.update({
            "Modulation Active": 1, "Modulation Type": 0, "Modulation Sync": 0,
            "Modulation Rate": 0.18, "Modulation Depth": depth,
            "Modulation Width": width, "Modulation Amount Main Vocals": mix,
        })
        truth.update(chorus_depth=depth, chorus_mix=mix, chorus_width=width)
    if "harmony" in kinds:
        scale = int(rng.integers(0, 2))
        interval = int(rng.choice([-4, -2, 2, 4] if scale else [-7, -4, -3, 3, 4, 7]))
        settings.update({
            "Harmonies Section Active": 1, "Harmonies MIDI Mode": 0,
            "Scale": scale, "Key Root Note": 0, "Harmonies DI Mute": 0,
            "Harmonies DI Level": 0.9411765, "Harmonies Level": 0.8,
            "Harmonies Width": 1, "Harmonies Pitch Randomization": 0,
            "Harmonies Time Randomization": 0, "Harmonies Low Cut": 0,
            "Harmonies High Cut": 1, "Harmonies Scale Snap": 0,
        })
        for pair in range(1, 5):
            settings[f"Link Voice Pair {pair}"] = 0
            for side in ("L", "R"):
                settings[f"Voice {pair} {side} Active"] = int(pair == 1 and side == "L")
        settings.update({
            "Voice 1 L Pan": 0.0, "Voice 1 L Level": 0.66, "Voice 1 L Octave": 1,
            "Voice 1 L Offset": 0.5, "Voice 1 L Semitones": (interval + 12) / 24
            if not scale else 0.5, "Voice 1 L Interval": (interval + 7) / 14 if scale else 0.5,
        })
        truth.update(harmony_scale=float(scale), harmony_interval=float(interval),
                     harmony_above=float(interval > 0))
    if "tune" in kinds:
        speed = rng.uniform(0.2, 1)
        settings.update({
            "Tune Active": 1, "Tune Retune": 1, "Tune Attack": speed,
            "Tune Tolerance": 0, "Tune Humanize": 0, "Scale": 0,
        })
        truth["tune_strength"] = speed
    if "sat" in kinds:
        gain = rng.uniform(0.2, 0.85)
        settings.update({
            "Saturation Active": 1, "Saturation Type": 1, "Saturation Gain": gain,
            "Saturation Mix": 1, "Saturation Output": 0.5, "Saturation Low Cut": 0,
        })
        truth["sat_gain"] = gain
    if "comp" in kinds:
        amount = rng.uniform(0.25, 0.9)
        settings.update({
            "Compressor Active": 1, "Compressor Type": 0, "Compressor Tube Mode": 0,
            "Compressor Tube Compression": amount, "Compressor Tube Gain": 0.4,
            "Compressor Tube Output": 0.5,
        })
        truth["comp_amount"] = amount
    if "eq" in kinds:
        tilt = float(rng.choice([-1, 1]) * rng.uniform(4, 12))
        settings.update({
            "EQ Active": 1, "EQ Gain Scale": 1, "EQ Output": 0.5,
            "EQ High Shelf Active": 1, "EQ High Shelf Gain": (tilt + 24) / 48,
        })
        # Existing EQ High Shelf Frequency defaults to 4420 Hz; use it explicitly.
        settings["EQ High Shelf Frequency"] = 0.7388758
        for name in ("High Pass", "Low Shelf", "Band 1", "Band 2", "Band 3", "Band 4",
                     "Low Pass"):
            settings[f"EQ {name} Active"] = 0
        truth["eq_tilt_db"] = tilt
    return settings, truth


def probe_metrics(audio: np.ndarray, dry: np.ndarray, truth: dict[str, float]) -> None:
    """Measure impulse-response decay and first repeat, independently of vocal analysis."""
    end = round((LEAD_IN - 0.1) * RATE)
    direct = int(np.argmax(np.max(abs(dry[:, :end]), axis=0)))
    if truth["reverb"] and not truth["delay"]:
        # Schroeder energy integration, linear fit over -5..-35 dB after direct transient.
        start = direct + round((truth["reverb_pre_ms"] / 1000 + 0.025) * RATE)
        tail = audio[:, start:end].astype(float)
        power = np.sum(tail**2, axis=0)
        edc = np.cumsum(power[::-1])[::-1]
        if edc[0] > 1e-12:
            db = 10 * np.log10(np.maximum(edc / edc[0], 1e-12))
            mask = (db < -5) & (db > -35)
            if mask.sum() > RATE * 0.02:
                slope = np.polyfit(np.arange(len(db))[mask] / RATE, db[mask], 1)[0]
                if slope < -1:
                    truth["reverb_rt60"] = float(-60 / slope)
    if truth["delay"] and not truth["reverb"]:
        begin = direct + int(0.045 * RATE)
        repeat = begin + int(np.argmax(np.max(abs(audio[:, begin:end]), axis=0)))
        truth["delay_ms"] = 1000 * (repeat - direct) / RATE


def pb_render(
    source: np.ndarray, kinds: tuple[str, ...], rng: np.random.Generator
) -> tuple[np.ndarray, dict[str, float]]:
    truth = {effect: float(effect in kinds) for effect in EFFECTS}
    dry = np.stack([source, source])
    y = dry.copy()
    if "reverb" in kinds:
        room, pre, mix = rng.uniform([0.25, 0.005, 0.2], [0.86, 0.08, 0.7])
        wet = pb.Reverb(room_size=room, damping=0.45, wet_level=1, dry_level=0,
                        width=1)(y, RATE)
        shift = round(pre * RATE)
        y = (1 - mix) * y + mix * np.pad(wet[:, :-shift], ((0, 0), (shift, 0)))
        truth.update(reverb_pre_ms=pre * 1000, reverb_mix=mix)
    if "delay" in kinds:
        delay, mix, feedback = rng.uniform([0.09, 0.18, 0.2], [0.85, 0.68, 0.65])
        ping = int(rng.integers(0, 2))
        if ping:
            # Alternate independently rendered delayed copies; no stereo crossfeed ambiguity.
            for i in range(1, 12):
                shift = round(delay * RATE * i)
                if shift >= y.shape[1]:
                    break
                y[(i - 1) % 2, shift:] += mix * feedback**(i - 1) * source[:-shift]
        else:
            y = pb.Delay(delay_seconds=delay, feedback=feedback, mix=mix)(y, RATE)
        truth.update(delay_ms=delay * 1000, delay_feedback=feedback, delay_mix=mix,
                     delay_ping=float(ping))
    if "chorus" in kinds:
        depth, mix = rng.uniform([0.25, 0.25], [0.85, 0.75])
        y = pb.Chorus(rate_hz=1.1, depth=depth, centre_delay_ms=8, feedback=0,
                      mix=mix)(y, RATE)
        truth.update(chorus_depth=depth, chorus_mix=mix)
    if "doubler" in kinds:
        # Two slightly detuned and delayed copies with the original in the center.
        level = float(rng.uniform(-12, 0))
        spread = float(rng.uniform(0.2, 0.9))
        for channel, sign in enumerate((-1, 1)):
            wet = pb.PitchShift(semitones=sign * 0.16 * spread)(source, RATE)
            shift = round((0.012 + 0.015 * channel) * RATE)
            y[channel, shift:] += 10**(level / 20) * wet[:-shift]
        truth.update(doubler_db=level, doubler_spread=spread)
    if "harmony" in kinds:
        interval = int(rng.choice([-7, -4, -3, 3, 4, 7]))
        y[0] += 0.6 * pb.PitchShift(semitones=interval)(source, RATE)
        truth.update(harmony_scale=0.0, harmony_interval=float(interval),
                     harmony_above=float(interval > 0))
    if "sat" in kinds:
        gain = rng.uniform(6, 21)
        y = pb.Distortion(drive_db=gain)(y, RATE)
        truth["sat_drive_db"] = gain
    if "comp" in kinds:
        ratio = rng.uniform(2, 8)
        y = pb.Compressor(threshold_db=-24, ratio=ratio, attack_ms=5, release_ms=100)(y, RATE)
        truth["comp_ratio"] = ratio
    if "eq" in kinds:
        tilt = float(rng.choice([-1, 1]) * rng.uniform(4, 12))
        y = pb.HighShelfFilter(cutoff_frequency_hz=4420, gain_db=tilt, q=0.7)(y, RATE)
        truth["eq_tilt_db"] = tilt
    probe_metrics(y, dry, truth)
    return y, truth


def save_example(
    folder: Path, identifier: str, audio: np.ndarray, record: dict[str, Any]
) -> None:
    # The analyzer never sees the response to the calibration pulse.
    audio = audio[:, int(LEAD_IN * RATE):]
    if not np.isfinite(audio).all() or np.max(abs(audio)) < 1e-6:
        raise ValueError(f"Invalid audio: {identifier}")
    wavfile.write(folder / f"{identifier}.wav", RATE, audio.T.astype(np.float32))
    (folder / f"{identifier}.json").write_text(json.dumps(record, indent=2) + "\n")


def render_track(
    path: Path, root: Path, engine: str, repeat: int, index: int, split: str
) -> None:
    rng = np.random.default_rng(20261203 + index * 97 + int(engine == "pb"))
    folder = root / "renders" / engine / path.stem
    folder.mkdir(parents=True, exist_ok=False)
    source = make_source(path)
    kinds: list[tuple[str, ...]] = [()] + [(effect,) for effect in EFFECTS
                    if engine == "au" or effect != "tune"
                    for _ in range(repeat)]
    kinds += [("reverb", "delay"), ("reverb", "doubler", "comp"), ("delay", "chorus", "eq")]
    group = (f"vocadito:{path.stem}" if split == "phrases" else path.stem.split("_")[0])
    metadata = {
        "engine": engine, "source": str(path), "source_sha256": hash_file(path),
        "group": group, "split": split,
    }
    if engine == "pb":
        for i, effects in enumerate(kinds):
            audio, truth = pb_render(source, effects, rng)
            save_example(folder, f"{i:02d}", audio, {**metadata, "truth": truth})
        return
    raw = folder / "source.f32"
    source.tofile(raw)
    jobs: list[dict[str, Any]] = []
    truths: list[dict[str, float]] = []
    for i, effects in enumerate(kinds):
        settings, truth = au_settings(effects, rng)
        jobs.append({"id": f"job-{i:02d}", "settings": settings, "midi": False})
        truths.append(truth)
    manifest = folder / "jobs.json"
    manifest.write_text(json.dumps(jobs, indent=2))
    with (folder / "host.log").open("w") as log:
        subprocess.run([str(root / "host"), str(raw), str(manifest), str(folder)],
                       check=True, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
    dry_blocks = np.fromfile(folder / "job-00.f32", "<f4").reshape(-1, 2, BLOCK)
    dry = dry_blocks.transpose(1, 0, 2).reshape(2, -1)
    for i, (job, truth) in enumerate(zip(jobs, truths, strict=True)):
        actual = json.loads((folder / f"{job['id']}.json").read_text())
        mismatches = {k: [v, actual[k]] for k, v in job["settings"].items()
                      if abs(actual[k] - v) > 0.0001}
        audio = np.fromfile(folder / f"{job['id']}.f32", "<f4").reshape(-1, 2, BLOCK)
        audio = audio.transpose(1, 0, 2).reshape(2, -1)
        probe_metrics(audio, dry, truth)
        save_example(folder, f"{i:02d}", audio, {**metadata, "truth": truth,
                     "settings": job["settings"], "readback": actual, "mismatch": mismatches})
    print(engine, path.name, len(jobs), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--engine", choices=("au", "pb"), required=True)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--split", choices=("tune", "test", "phrases"), required=True)
    args = parser.parse_args()
    if args.split == "phrases":
        # Six distinct vocadito singers; AU subset fixed before evaluation.
        ids = (1, 2, 10, 13, 35, 37) if args.engine == "pb" else (2, 10)
        selected = [(100 + i, args.root / "vocadito" / "Audio" / f"vocadito_{i}.wav")
                    for i in ids]
    else:
        paths = sorted((args.root / "vocalset").glob("*.wav"))
        if not paths:
            raise ValueError("Missing VocalSet source files")
        selected = [(i, p) for i, p in enumerate(paths)
                    if ("tune" if int(p.stem.split("_")[0][1:]) <= 6 else "test") == args.split]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for _ in pool.map(lambda pair: render_track(pair[1], args.root, args.engine,
                              args.repeat, pair[0], args.split), selected):
            pass


if __name__ == "__main__":
    main()
