from __future__ import annotations

import json
from typing import Any

import numpy as np
import soundfile as sf
from numpy.typing import NDArray
from scipy.signal import butter, sosfilt

from scripts.evaluate_notes import score_notes
from scripts.factorial_data import counts_metric
from scripts.note_model import (
    WINDOW_SAMPLES,
    NoteNetwork,
    decode_notes,
    note_features,
    note_targets,
    predict_recording,
)
from scripts.prepare_note_data import DATA
from scripts.research_model import HOP, SR

Records = list[dict[str, Any]]
NOISES = ("silence", "white", "pink", "brown", "hum", "bandpass", "pops")


def load_records(split: str) -> Records:
    manifest = json.loads((DATA / "manifest.json").read_text())
    result = []
    for row in manifest["records"]:
        if row["split"] == split:
            audio, rate = sf.read(DATA / row["audio"], dtype="float32")
            if rate != SR or audio.ndim != 1:
                raise ValueError("Unexpected prepared audio format")
            result.append(
                {
                    **row,
                    "wave": audio,
                    "notes": json.loads((DATA / row["labels"]).read_text())["notes"],
                }
            )
    if not result:
        raise ValueError(f"No records for split: {split}")
    return result


def bandpass(audio: NDArray[np.float32], low: float, high: float) -> NDArray[np.float32]:
    return sosfilt(butter(2, [low, high], btype="bandpass", fs=SR, output="sos"), audio).astype(
        np.float32
    )


def augment(
    audio: NDArray[np.float32], rng: np.random.Generator, drive: bool, filtered: bool
) -> NDArray[np.float32]:
    result = audio.copy()
    if drive:
        peak = max(float(np.max(np.abs(result))), 1e-5)
        result = np.tanh(result / peak * float(rng.uniform(2, 15))).astype(np.float32)
        result = sosfilt(
            butter(2, float(rng.uniform(3000, 6500)), fs=SR, output="sos"), result
        ).astype(np.float32)
    if filtered:
        low = float(rng.uniform(100, 1800))
        result = bandpass(result, low, float(rng.uniform(max(2200, low * 1.8), 6500)))
    peak = max(float(np.max(np.abs(result))), 1e-5)
    result *= 0.8 / peak * 10 ** (float(rng.uniform(-42, 0)) / 20)
    return result


def noise(rng: np.random.Generator, name: str, length: int = WINDOW_SAMPLES) -> NDArray[np.float32]:
    audio: NDArray[Any] = rng.normal(size=length)
    time = np.arange(length) / SR
    if name == "silence":
        return np.zeros(length, dtype=np.float32)
    if name in ("pink", "brown"):
        spectrum = np.fft.rfft(audio)
        spectrum[0] = 0
        spectrum[1:] /= np.arange(1, len(spectrum)) ** (0.5 if name == "pink" else 1)
        audio = np.fft.irfft(spectrum, n=length)
    elif name == "hum":
        base = float(rng.choice((50, 60)))
        audio = np.sum(
            [
                np.sin(2 * np.pi * base * h * time + rng.uniform(0, 2 * np.pi)) / h
                for h in range(1, 8)
            ],
            axis=0,
        )
    elif name == "bandpass":
        low = float(rng.uniform(100, 1800))
        audio = bandpass(audio.astype(np.float32), low, float(rng.uniform(3300, 6500)))
    elif name == "pops":
        envelope = np.zeros(length)
        for _ in range(int(rng.integers(1, 8))):
            begin = int(rng.integers(0, max(1, length - 500)))
            size = min(1000, length - begin)
            envelope[begin : begin + size] += np.exp(-np.arange(size) / 100)
        audio *= envelope
    elif name != "white":
        raise ValueError(f"Unknown noise type: {name}")
    rms = max(float(np.sqrt(np.mean(audio**2))), 1e-12)
    return (audio / rms * 10 ** (float(rng.uniform(-80, -25)) / 20)).astype(np.float32)


def training_batch(
    records: Records, seed: int, step: int, config: dict[str, Any]
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    rng = np.random.default_rng(np.random.SeedSequence([seed, step]))
    inputs, targets = [], []
    for _ in range(config["foreground_batch_size"]):
        row = records[int(rng.integers(len(records)))]
        maximum = max(0, (len(row["wave"]) - WINDOW_SAMPLES) // HOP)
        begin = int(rng.integers(maximum + 1)) * HOP
        audio = row["wave"][begin : begin + WINDOW_SAMPLES]
        audio = np.pad(audio, (0, WINDOW_SAMPLES - len(audio)))
        audio = augment(audio, rng, bool(rng.random() < 0.5), bool(rng.random() < 0.35))
        inputs.append(note_features(audio))
        targets.append(note_targets(row["notes"], begin / SR, inputs[-1].shape[-1]))
    for _ in range(config["background_batch_size"]):
        inputs.append(note_features(noise(rng, str(rng.choice(NOISES)))))
        targets.append(np.zeros_like(targets[0]))
    return np.stack(inputs), np.stack(targets)


def development_cases(records: Records, quick: bool) -> Records:
    result = []
    for row in records[:2] if quick else records:
        audio = row["wave"][: SR * 12] if quick else row["wave"]
        duration = len(audio) / SR
        reference = [
            {**n, "end_seconds": min(n["end_seconds"], duration)}
            for n in row["notes"]
            if n["start_seconds"] < duration
        ]
        for mode in ("clean", "drive", "bandpass_guitar", "quiet_drive"):
            rng = np.random.default_rng(91047)
            wave = audio.copy()
            if "drive" in mode:
                wave = augment(wave, rng, True, False)
                wave *= 0.8 / max(float(np.max(np.abs(wave))), 1e-5)
            if mode == "bandpass_guitar":
                wave = bandpass(wave, 700, 2200)
            if mode == "quiet_drive":
                wave *= 10 ** (-36 / 20)
            result.append({"id": row["id"], "mode": mode, "wave": wave, "notes": reference})
    rng = np.random.default_rng(91048)
    for name in NOISES:
        wave = noise(rng, name)
        if name == "bandpass":
            wave = bandpass(noise(rng, "white"), 700, 2200)
        result.append({"id": name, "mode": f"noise:{name}", "wave": wave, "notes": []})
    return result


def evaluate(model: NoteNetwork, cases: Records, device: str) -> dict[str, Any]:
    rows = []
    grouped: dict[str, dict[str, list[int]]] = {}
    noise_counts = {}
    for case in cases:
        duration = len(case["wave"]) / SR
        probability = predict_recording(model, case["wave"], device)
        predicted = decode_notes(probability, duration)
        scores = {
            "onset": score_notes(case["notes"], predicted, 0.05, False),
            "onset_offset": score_notes(case["notes"], predicted, 0.05, True),
        }
        rows.append({"id": case["id"], "mode": case["mode"], "scores": scores})
        if case["mode"].startswith("noise:"):
            noise_counts[case["mode"]] = len(predicted) * 60 / duration
            continue
        group = grouped.setdefault(case["mode"], {key: [0, 0, 0] for key in scores})
        for key, score in scores.items():
            for i, name in enumerate(("matched_notes", "false_positives", "false_negatives")):
                group[key][i] += score[name]
    return {
        "groups": {
            mode: {key: counts_metric(value) for key, value in scores.items()}
            for mode, scores in grouped.items()
        },
        "noise_false_notes_per_minute": noise_counts,
        "cases": rows,
        "scope": "Discrete performed notes only; source labels unreviewed; development data",
    }
