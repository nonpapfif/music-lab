from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.optimize import nnls
from scipy.signal import butter, find_peaks, sosfilt, stft

from scripts.evaluate_notes import score_notes

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / ".cache/numba"))

SR = 22050
HOP = 220
DURATION = 2.0
SAMPLES = int(SR * DURATION)
FRAMES = SAMPLES // HOP + 1
LOW = 36
PITCHES = 65
KINDS = ("performed", "effect_pitch", "effect_repeat")
FREQUENCIES = 440 * 2 ** ((np.arange(28, 112.01, 1 / 3) - 69) / 12)
Bank = dict[tuple[int, int], NDArray[np.float32]]
Note = tuple[float, float, int, int]


def load_bank(path: Path) -> Bank:
    with np.load(path) as source:
        result = {}
        for key in source.files:
            string, fret = key.split("_")
            result[(int(string), int(fret))] = source[key].copy()
        return result


def chord_shapes(bank: Bank) -> list[list[tuple[int, int]]]:
    shapes = []
    for fret in range(11):
        for offsets in ((0, 2, 2, 1, 0, 0), (0, 2, 2, 0, 0, 0)):
            shape = [(6 - i, fret + offset) for i, offset in enumerate(offsets)]
            if all(position in bank for position in shape):
                shapes.append(shape)
        for low_string in (6, 5):
            shape = [(low_string, fret), (low_string - 1, fret + 2), (low_string - 2, fret + 2)]
            if all(position in bank for position in shape):
                shapes.append(shape)
    if not shapes:
        raise ValueError("No complete chord shapes in source bank")
    return shapes


def targets(notes: list[Note]) -> NDArray[np.float32]:
    output = np.zeros((9, PITCHES, FRAMES), dtype=np.float32)
    times = np.arange(FRAMES) * HOP / SR
    for start, end, pitch, kind in notes:
        if not LOW <= pitch < LOW + PITCHES:
            raise ValueError(f"Pitch outside the declared model range: {pitch}")
        index = pitch - LOW
        output[kind * 3, index, (times >= start) & (times < end)] = 1
        for head, when in ((kind * 3 + 1, start), (kind * 3 + 2, end)):
            if 0 <= when < DURATION:
                frame = round(when * SR / HOP)
                output[head, index, max(0, frame - 1) : min(FRAMES, frame + 2)] = 1
    return output


def features(audio: NDArray[np.float32]) -> NDArray[np.float32]:
    if audio.ndim not in (1, 2):
        raise ValueError("Expected mono or sample-by-channel audio")
    waveform = audio[None, :] if audio.ndim == 1 else audio.T
    channels = []
    for length in (1024, 8192):
        frequencies, _, spectrum = stft(
            waveform,
            fs=SR,
            window="hann",
            nperseg=length,
            noverlap=length - HOP,
            boundary="zeros",
            padded=False,
        )
        positions = FREQUENCIES / (frequencies[1] - frequencies[0])
        left = np.floor(positions).astype(int)
        fraction = (positions - left)[:, None]
        magnitude = np.sqrt(np.mean(np.abs(spectrum) ** 2, axis=0))
        interpolated = magnitude[left] * (1 - fraction) + magnitude[left + 1] * fraction
        channels.append(np.log1p(100 * interpolated))
    result = np.stack(channels).astype(np.float32)
    result = (result - result.mean()) / max(float(result.std()), 1e-4)
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite spectral features")
    return result


def make_audio(
    bank: Bank,
    shapes: list[list[tuple[int, int]]],
    rng: np.random.Generator,
    effect: str | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32], list[Note], str]:
    from scripts.prepare_research_data import OPEN_PITCHES

    polyphonic = bool(rng.random() < 0.6)
    count = int(rng.integers(1, 4 if polyphonic else 6))
    starts = np.linspace(0.15, 1.5, count) + rng.uniform(-0.03, 0.03, count)
    events: list[tuple[float, float, int, int]] = []
    keys = list(bank)
    for group, start in enumerate(starts):
        positions = (
            shapes[int(rng.integers(len(shapes)))].copy()
            if polyphonic
            else [keys[int(rng.integers(len(keys)))]]
        )
        if rng.random() < 0.5:
            positions.reverse()
        spacing = float(rng.uniform(0.004, 0.022))
        for order, (string, fret) in enumerate(positions):
            begin = float(start + order * spacing)
            end = min(begin + float(rng.uniform(0.18, 0.7)), DURATION - 0.02)
            if not polyphonic and group + 1 < len(starts):
                end = min(end, float(starts[group + 1]) - 0.02)
            events.append((begin, end, string, fret))
    events.sort()
    audio = np.zeros(SAMPLES, dtype=np.float32)
    notes: list[Note] = []
    for index, (start, end, string, fret) in enumerate(events):
        following = [event[0] for event in events[index + 1 :] if event[2] == string]
        if following:
            end = min(end, min(following) - 0.005)
        if end <= start:
            continue
        begin_sample = round(start * SR)
        length = min(round((end - start) * SR), SAMPLES - begin_sample)
        waveform = bank[(int(string), int(fret))][:length].copy()
        fade = min(220, length)
        waveform[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
        audio[begin_sample : begin_sample + length] += waveform * float(rng.uniform(0.4, 1))
        notes.append((start, end, OPEN_PITCHES[int(string)] + int(fret), 0))
    audio *= 0.65 / max(float(np.max(np.abs(audio))), 1e-4)
    effect = effect or str(rng.choice(["clean", "drive", "delay", "octave", "drive_delay"]))
    if effect in ("drive", "drive_delay"):
        gain = float(rng.uniform(2, 15))
        audio = np.tanh(gain * audio).astype(np.float32)
        cutoff = float(rng.uniform(3000, 6500))
        audio = sosfilt(butter(2, cutoff, fs=SR, output="sos"), audio).astype(np.float32)
    if effect == "octave":
        import librosa

        shifted = librosa.effects.pitch_shift(audio, sr=SR, n_steps=12)
        audio = (audio + 0.45 * shifted).astype(np.float32)
        notes.extend((start, end, pitch + 12, 1) for start, end, pitch, _ in notes.copy())
    if effect in ("delay", "drive_delay"):
        original = audio.copy()
        dry_notes = notes.copy()
        delay = float(rng.choice([0.125, 0.2, 0.3]))
        for repeat in (1, 2):
            shift = round(delay * repeat * SR)
            audio[shift:] += (0.4**repeat) * original[:-shift]
            notes.extend(
                (start + delay * repeat, min(end + delay * repeat, DURATION), pitch, 2)
                for start, end, pitch, _ in dry_notes
                if start + delay * repeat < DURATION
            )
    noise = float(np.sqrt(np.mean(audio * audio))) * 10 ** (-float(rng.uniform(28, 50)) / 20)
    audio += rng.normal(0, noise, SAMPLES).astype(np.float32)
    audio /= max(float(np.max(np.abs(audio))), 0.1)
    return audio, targets(notes), notes, effect


def make_example(
    bank: Bank,
    shapes: list[list[tuple[int, int]]],
    rng: np.random.Generator,
    effect: str | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32], list[Note], str]:
    audio, y, notes, effect = make_audio(bank, shapes, rng, effect)
    return features(audio), y, notes, effect


class PitchNetwork(torch.nn.Module):
    def __init__(self, width: int = 16, input_channels: int = 2) -> None:
        super().__init__()
        self.encoder = torch.nn.Sequential(
            torch.nn.Conv2d(input_channels, width, 3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(width, width * 2, (5, 3), stride=(3, 1), padding=(2, 1)),
            torch.nn.ReLU(),
            torch.nn.Conv2d(width * 2, width * 2, (5, 3), stride=(3, 1), padding=(2, 1)),
            torch.nn.ReLU(),
        )
        bins = (len(FREQUENCIES) + 8) // 9
        self.temporal = torch.nn.Sequential(
            torch.nn.Conv1d(width * 2 * bins, 128, 1),
            torch.nn.ReLU(),
            torch.nn.Conv1d(128, 128, 5, padding=2),
            torch.nn.ReLU(),
            torch.nn.Conv1d(128, 9 * PITCHES, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(x)
        batch, channels, bins, frames = encoded.shape
        return self.temporal(encoded.reshape(batch, channels * bins, frames)).reshape(
            batch, 9, PITCHES, frames
        )


def decode(probabilities: NDArray[np.float32], kind: int) -> list[dict[str, Any]]:
    result = []
    for pitch in range(PITCHES):
        active = probabilities[kind * 3, pitch] >= 0.5
        changes = np.diff(np.pad(active.astype(int), (1, 1)))
        for start, end in zip(
            np.flatnonzero(changes == 1), np.flatnonzero(changes == -1), strict=True
        ):
            if end - start < 3:
                continue
            peaks, _ = find_peaks(
                probabilities[kind * 3 + 1, pitch, start:end], height=0.6, distance=3
            )
            boundaries = [int(start), *[int(start + peak) for peak in peaks if peak >= 3], int(end)]
            for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
                if right - left >= 3:
                    result.append(
                        {
                            "start_seconds": left * HOP / SR,
                            "end_seconds": right * HOP / SR,
                            "midi_pitch": LOW + pitch,
                            "kind": KINDS[kind],
                        }
                    )
    return result


def evaluate_model(
    model: PitchNetwork,
    examples: list[tuple[Any, ...]],
    device: str,
) -> dict[str, Any]:
    model.eval()
    counts = np.zeros((3, 3), dtype=np.int64)
    note_counts = np.zeros((3, 3), dtype=np.int64)
    effect_counts: dict[str, NDArray[np.int64]] = {}
    with torch.no_grad():
        for x, y, notes, effect in examples:
            per_effect = effect_counts.setdefault(effect, np.zeros((3, 3), dtype=np.int64))
            probabilities = model(torch.from_numpy(x[None]).to(device)).sigmoid().cpu().numpy()[0]
            for kind in range(3):
                predicted = probabilities[kind * 3] >= 0.5
                expected = y[kind * 3] > 0
                values = [
                    np.sum(predicted & expected),
                    np.sum(predicted & ~expected),
                    np.sum(~predicted & expected),
                ]
                counts[kind] += values
                per_effect[kind] += values
                reference = [
                    {
                        "start_seconds": start,
                        "end_seconds": end,
                        "midi_pitch": pitch,
                        "kind": KINDS[kind],
                    }
                    for start, end, pitch, origin in notes
                    if origin == kind
                ]
                scored = score_notes(reference, decode(probabilities, kind), 0.05, False)
                note_counts[kind] += [
                    scored["matched_notes"],
                    scored["false_positives"],
                    scored["false_negatives"],
                ]
    report = {}
    for kind, name in enumerate(KINDS):
        metrics = {}
        for title, values in (("frame", counts[kind]), ("note_onset_50ms", note_counts[kind])):
            tp, fp, fn = map(int, values)
            metrics[title] = {
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
            }
        report[name] = metrics
    report["by_effect_frame_f1"] = {
        effect: {
            KINDS[kind]: 2 * int(tp) / (2 * int(tp) + int(fp) + int(fn)) if tp + fp + fn else None
            for kind, (tp, fp, fn) in enumerate(counts_for_effect)
        }
        for effect, counts_for_effect in effect_counts.items()
    }
    model.train()
    return report


def harmonic_baseline(examples: list[tuple[Any, ...]]) -> dict[str, Any]:
    log_frequencies = 69 + 12 * np.log2(FREQUENCIES / 440)
    dictionary = np.zeros((len(FREQUENCIES), PITCHES))
    for index in range(PITCHES):
        for harmonic in range(1, 9):
            center = LOW + index + 12 * np.log2(harmonic)
            dictionary[:, index] += (
                np.exp(-0.5 * ((log_frequencies - center) / 0.3) ** 2) / harmonic
            )
    dictionary /= np.maximum(np.linalg.norm(dictionary, axis=0), 1e-8)
    tp = fp = fn = 0
    for x, y, _, _ in examples[:6]:
        for frame in range(0, FRAMES, 10):
            activation, _ = nnls(dictionary, np.maximum(x[1, :, frame], 0))
            predicted = activation > max(float(activation.max()) * 0.3, 0.25)
            expected = np.max(y[[0, 3, 6], :, frame], axis=0) > 0
            tp += int(np.sum(predicted & expected))
            fp += int(np.sum(predicted & ~expected))
            fn += int(np.sum(~predicted & expected))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "all_sounding_pitch_frame_f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "scope": "Sparse frame sample; approximate NNLS on spectral features; no origin split",
    }
