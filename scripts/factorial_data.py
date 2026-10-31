from __future__ import annotations

from typing import Any

import numpy as np
import soundfile as sf
import torch
from numpy.typing import NDArray
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, find_peaks, resample_poly, sosfilt

from scripts.check_pair import energy_envelope, inspect_pair
from scripts.evaluate_notes import score_notes
from scripts.midi_to_notes import read_midi
from scripts.research_model import (
    DURATION,
    HOP,
    KINDS,
    ROOT,
    SAMPLES,
    SR,
    Bank,
    Note,
    PitchNetwork,
    chord_shapes,
    decode,
    features,
    load_bank,
    make_audio,
)

NOISE_TYPES = ("silence", "white", "lowpass", "hum")
Case = dict[str, Any]


def factorial_features(audio: NDArray[np.float32], level_channel: bool) -> NDArray[np.float32]:
    spectrum = features(audio)
    level = np.zeros_like(spectrum[:1])
    if level_channel:
        power = audio.astype(np.float64) ** 2
        if audio.ndim == 2:
            power = power.mean(axis=1)
        power = uniform_filter1d(power, 441)
        positions = np.minimum(np.arange(spectrum.shape[-1]) * HOP, len(audio) - 1)
        db = 10 * np.log10(np.maximum(power[positions], 1e-12))
        level[:] = ((np.clip(db, -120, 6) + 60) / 30).astype(np.float32)
    return np.concatenate((spectrum, level), axis=0)


def background_audio(
    rng: np.random.Generator, noise_type: str | None = None
) -> tuple[NDArray[np.float32], str]:
    noise_type = noise_type or str(rng.choice(NOISE_TYPES))
    wave = rng.normal(size=SAMPLES).astype(np.float32)
    if noise_type == "silence":
        return np.zeros(SAMPLES, dtype=np.float32), noise_type
    if noise_type == "lowpass":
        wave = sosfilt(butter(2, float(rng.uniform(500, 4000)), fs=SR, output="sos"), wave)
    elif noise_type == "hum":
        time = np.arange(SAMPLES) / SR
        base = float(rng.choice((50, 60))) + float(rng.uniform(-0.2, 0.2))
        wave = (
            sum(
                np.sin(2 * np.pi * base * harmonic * time + rng.uniform(0, 2 * np.pi)) / harmonic
                for harmonic in range(1, 7)
            )
            + 0.05 * wave
        )
    elif noise_type != "white":
        raise ValueError(f"Unknown background type: {noise_type}")
    rms = float(np.sqrt(np.mean(wave * wave)))
    amplitude = 10 ** (float(rng.uniform(-100, -30)) / 20)
    return (wave * amplitude / max(rms, 1e-12)).astype(np.float32), noise_type


def training_batch(
    bank: Bank,
    shapes: list[list[tuple[int, int]]],
    seed: int,
    step: int,
    level_channel: bool,
    config: dict[str, Any],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    foreground_rng = np.random.default_rng(np.random.SeedSequence([seed, step, 0]))
    gain_rng = np.random.default_rng(np.random.SeedSequence([seed, step, 1]))
    background_rng = np.random.default_rng(np.random.SeedSequence([seed, step, 2]))
    inputs, labels = [], []
    for _ in range(config["foreground_batch_size"]):
        audio, y, _, _ = make_audio(bank, shapes, foreground_rng)
        gain = 10 ** (float(gain_rng.uniform(*config["gain_db_range"])) / 20)
        inputs.append(factorial_features(audio * gain, level_channel))
        labels.append(y)
    for _ in range(config["background_batch_size"]):
        audio, _ = background_audio(background_rng)
        inputs.append(factorial_features(audio, level_channel))
        labels.append(np.zeros_like(labels[0]))
    return np.stack(inputs), np.stack(labels)


def arrangement(notes: list[Note]) -> str:
    played = [n for n in notes if n[3] == 0]
    return (
        "strum"
        if any(a[0] < b[1] and b[0] < a[1] for i, a in enumerate(played) for b in played[i + 1 :])
        else "single"
    )


def validation_cases(config: dict[str, Any]) -> list[Case]:
    bank = load_bank(ROOT / "data/continuous-v1/validation_p2.npz")
    shapes = chord_shapes(bank)
    rng = np.random.default_rng(config["validation_seed"])
    modes = ("clean", "drive", "delay", "octave", "drive_delay")
    cases = []
    for index in range(config["validation_base_examples"]):
        audio, _, notes, effect = make_audio(bank, shapes, rng, modes[index % len(modes)])
        for gain_db in config["validation_gain_db"]:
            cases.append(
                {
                    "x": factorial_features(audio * 10 ** (gain_db / 20), True),
                    "notes": notes,
                    "gain_db": gain_db,
                    "arrangement": arrangement(notes),
                    "effect": effect,
                    "base_index": index,
                }
            )
    noise_rng = np.random.default_rng(config["validation_seed"] + 1000000)
    for index in range(config["validation_noise_examples"]):
        audio, noise_type = background_audio(noise_rng, NOISE_TYPES[index % len(NOISE_TYPES)])
        cases.append({"x": factorial_features(audio, True), "notes": [], "noise_type": noise_type})
    return cases


def input_for_arm(x: NDArray[np.float32], level_channel: bool) -> NDArray[np.float32]:
    if level_channel:
        return x
    result = x.copy()
    result[2] = 0
    return result


def counts_metric(values: list[int]) -> dict[str, Any]:
    tp, fp, fn = values
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
    }


def score_cases(model: PitchNetwork, cases: list[Case], level_channel: bool) -> dict[str, Any]:
    groups: dict[str, dict[str, list[int]]] = {}
    noise_counts = {name: 0 for name in KINDS}
    noise_types: dict[str, dict[str, int]] = {}
    noise_examples = 0
    model.eval()
    with torch.no_grad():
        for case in cases:
            x = input_for_arm(case["x"], level_channel)
            prediction = model(torch.from_numpy(x[None]).to("mps")).sigmoid().cpu().numpy()[0]
            is_noise = "noise_type" in case
            if is_noise:
                noise_examples += 1
            for kind, name in enumerate(KINDS):
                estimate = decode(prediction, kind)
                if is_noise:
                    noise_counts[name] += len(estimate)
                    by_type = noise_types.setdefault(case["noise_type"], {k: 0 for k in KINDS})
                    by_type[name] += len(estimate)
                    continue
                reference = [
                    {"start_seconds": s, "end_seconds": e, "midi_pitch": p, "kind": name}
                    for s, e, p, origin in case["notes"]
                    if origin == kind
                ]
                score = score_notes(reference, estimate, 0.05, False)
                keys = [f"gain:{case['gain_db']}", f"arrangement:{case['arrangement']}"]
                if case["gain_db"] <= -24:
                    keys.append("quiet")
                for key in keys:
                    row = groups.setdefault(key, {k: [0, 0, 0] for k in KINDS})[name]
                    for index, metric in enumerate(
                        ("matched_notes", "false_positives", "false_negatives")
                    ):
                        row[index] += score[metric]
    return {
        "notes": {
            key: {kind: counts_metric(values) for kind, values in group.items()}
            for key, group in groups.items()
        },
        "noise": {
            "examples": noise_examples,
            "duration_seconds": noise_examples * DURATION,
            "false_notes_by_kind": noise_counts,
            "false_notes_by_type": noise_types,
            "false_notes_per_minute": sum(noise_counts.values()) * 60 / (noise_examples * DURATION)
            if noise_examples
            else None,
        },
    }


def external_cases() -> tuple[dict[str, list[Case]], list[dict[str, Any]]]:
    root = ROOT / "data/continuous-v1/P3_music"
    sources = {}
    for name in ("directinput", "micamp"):
        audio, rate = sf.read(root / f"audio/{name}/{name}_01.wav", dtype="float32", always_2d=True)
        audio = resample_poly(audio, SR, rate, axis=0).astype(np.float32)
        duration = len(audio) / SR
        windows = []
        for start in np.arange(0, duration, 16):
            end = min(float(start + 16), duration)
            left = max(0.0, float(start) - 0.3)
            right = min(end + 0.3, duration)
            windows.append(
                {
                    "x": factorial_features(audio[round(left * SR) : round(right * SR)], True),
                    "offset": left,
                    "start": float(start),
                    "end": end,
                }
            )
        sources[name] = windows
    return sources, read_midi(root / "midi/midi_01.mid")


def alignment_audit(reference: list[dict[str, Any]]) -> dict[str, Any]:
    root = ROOT / "data/continuous-v1/P3_music"
    dry_path = root / "audio/directinput/directinput_01.wav"
    wet_path = root / "audio/micamp/micamp_01.wav"
    report = inspect_pair(dry_path, wet_path)
    audio, rate = sf.read(dry_path, dtype="float32", always_2d=True)
    envelope = energy_envelope(audio, rate)
    attack = uniform_filter1d(np.maximum(np.diff(envelope, prepend=envelope[0]), 0), 5)
    peaks, _ = find_peaks(attack, distance=25, prominence=max(float(attack.max()) * 0.02, 1e-9))
    peak_times = peaks / 1000
    starts = sorted(n["start_seconds"] for n in reference)
    groups = [s for i, s in enumerate(starts) if i == 0 or s - starts[i - 1] >= 0.03]
    deltas = []
    for start in groups:
        local = np.flatnonzero(np.abs(peak_times - start) <= 0.15)
        if len(local):
            index = local[int(np.argmax(attack[peaks[local]]))]
            deltas.append(float(peak_times[index] - start))
    report["midi"] = {
        "notes": len(reference),
        "shorter_than_50ms": sum(n["end_seconds"] - n["start_seconds"] < 0.05 for n in reference),
        "label_status": "source_midi_not_human_reviewed",
        "midi_shift_applied_seconds": 0.0,
        "attack_candidate_groups": len(groups),
        "attack_candidate_offsets_seconds": deltas,
        "attack_candidate_median_seconds": float(np.median(deltas)) if deltas else None,
        "limits": "Energy-rise candidates are not verified MIDI alignment",
    }
    return report


def score_external(
    model: PitchNetwork,
    sources: dict[str, list[Case]],
    reference: list[dict[str, Any]],
    level_channel: bool,
) -> dict[str, Any]:
    report = {}
    model.eval()
    with torch.no_grad():
        for name, windows in sources.items():
            estimate = []
            for window in windows:
                x = input_for_arm(window["x"], level_channel)
                prediction = model(torch.from_numpy(x[None]).to("mps")).sigmoid().cpu().numpy()[0]
                for n in decode(prediction, 0):
                    start = n["start_seconds"] + window["offset"]
                    if window["start"] <= start < window["end"]:
                        estimate.append(
                            {
                                **n,
                                "start_seconds": start,
                                "end_seconds": min(
                                    n["end_seconds"] + window["offset"], windows[-1]["end"]
                                ),
                            }
                        )
            report[name] = {
                str(ms): score_notes(reference, estimate, ms / 1000, False) for ms in (25, 50, 100)
            }
    return {
        "sources": report,
        "reference_notes": len(reference),
        "label_status": "source_midi_not_human_reviewed",
        "audio_shift_applied": False,
        "scope": "P3 music01 full recording; development only; music02 reserved",
    }
