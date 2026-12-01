from __future__ import annotations

from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.signal import find_peaks

from scripts.factorial_data import factorial_features
from scripts.research_model import FREQUENCIES, HOP, LOW, PITCHES, SR

WINDOW_HOPS = 400
WINDOW_SAMPLES = WINDOW_HOPS * HOP
NoteRows = list[dict[str, Any]]


def note_features(audio: NDArray[np.float32]) -> NDArray[np.float32]:
    if audio.ndim not in (1, 2) or not len(audio):
        raise ValueError("Expected nonempty mono or sample-by-channel audio")
    if audio.ndim == 2 and not audio.shape[1]:
        raise ValueError("Expected at least one channel")
    if not np.isfinite(audio).all():
        raise ValueError("Audio must be finite")
    frames = len(audio) // HOP + 1
    padding = [(0, max(0, 8192 - len(audio)))] + ([(0, 0)] if audio.ndim == 2 else [])
    padded = np.pad(audio, padding).astype(np.float32)
    return factorial_features(padded, True)[..., :frames]


def note_targets(notes: NoteRows, start: float, frames: int) -> NDArray[np.float32]:
    result = np.zeros((3, PITCHES, frames), dtype=np.float32)
    times = start + np.arange(frames) * HOP / SR
    for note in notes:
        pitch = round(note["midi_pitch"]) - LOW
        if not 0 <= pitch < PITCHES:
            raise ValueError("Source pitch exceeds the declared discrete model range")
        begin, end = note["start_seconds"], note["end_seconds"]
        result[0, pitch, (times >= begin) & (times < end)] = 1
        for head, when in ((1, begin), (2, end)):
            frame = round((when - start) * SR / HOP)
            if 0 <= frame < frames:
                result[head, pitch, frame] = 1
                for neighbor in (frame - 1, frame + 1):
                    if 0 <= neighbor < frames:
                        result[head, pitch, neighbor] = max(result[head, pitch, neighbor], 0.5)
    return result


def decode_notes(probability: NDArray[np.float32], duration: float) -> NoteRows:
    if probability.ndim != 3 or probability.shape[:2] != (3, PITCHES):
        raise ValueError("Expected frame, onset and offset probabilities")
    if not np.isfinite(probability).all() or not np.isfinite(duration) or duration <= 0:
        raise ValueError("Probabilities and duration must be finite and valid")
    result = []
    frame_count = probability.shape[-1]
    for pitch in range(PITCHES):
        frame, onset, offset = probability[:, pitch]
        active = frame >= 0.5
        attacks = find_peaks(np.pad(onset, (1, 1)), height=0.6)[0] - 1
        starts = [int(t) for t in attacks if active[max(0, t - 1) : min(frame_count, t + 3)].any()]
        rises = np.flatnonzero(np.diff(np.pad(active.astype(int), (1, 0))) == 1)
        starts.extend(int(t) for t in rises if not any(abs(t - s) <= 2 for s in starts))
        starts = sorted(set(starts))
        releases = find_peaks(np.pad(offset, (1, 1)), height=0.6)[0] - 1
        for index, begin in enumerate(starts):
            limit = starts[index + 1] if index + 1 < len(starts) else frame_count
            end = limit
            for t in range(begin + 1, limit):
                if t in releases or (not active[t] and (t + 1 == frame_count or not active[t + 1])):
                    end = t
                    break
            left, right = begin * HOP / SR, min(end * HOP / SR, duration)
            if right > left:
                result.append(
                    {
                        "start_seconds": left,
                        "end_seconds": right,
                        "midi_pitch": LOW + pitch,
                        "kind": "performed",
                    }
                )
    return sorted(result, key=lambda n: (n["start_seconds"], n["midi_pitch"]))


class TemporalBlock(torch.nn.Module):
    def __init__(self, dilation: int) -> None:
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Conv1d(128, 128, 3, padding=dilation, dilation=dilation),
            torch.nn.ReLU(),
            torch.nn.Conv1d(128, 128, 3, padding=dilation, dilation=dilation),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x + self.layers(x))


class NoteNetwork(torch.nn.Module):
    def __init__(self, dilations: list[int], width: int = 16) -> None:
        super().__init__()
        self.encoder = torch.nn.Sequential(
            torch.nn.Conv2d(3, width, 3, padding=1),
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
            *[TemporalBlock(dilation) for dilation in dilations],
        )
        self.attacks = torch.nn.Conv1d(128, PITCHES, 1)
        self.releases = torch.nn.Conv1d(128, PITCHES, 1)
        self.activity = torch.nn.Conv1d(128 + 2 * PITCHES, PITCHES, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(x)
        batch, channels, bins, frames = encoded.shape
        hidden = self.temporal(encoded.reshape(batch, channels * bins, frames))
        onset, offset = self.attacks(hidden), self.releases(hidden)
        frame = self.activity(torch.cat((hidden, onset.sigmoid(), offset.sigmoid()), dim=1))
        return torch.stack((frame, onset, offset), dim=1)


def merge_windows(
    windows: list[tuple[int, NDArray[np.float32]]], frames: int
) -> NDArray[np.float32]:
    result = np.zeros((3, PITCHES, frames), dtype=np.float32)
    weights = np.zeros(frames, dtype=np.float32)
    for begin, prediction in windows:
        count = min(prediction.shape[-1], frames - begin)
        local = np.maximum(0.05, 1 - np.abs(np.linspace(-1, 1, prediction.shape[-1])))
        result[..., begin : begin + count] += prediction[..., :count] * local[:count]
        weights[begin : begin + count] += local[:count]
    if (weights == 0).any():
        raise ValueError("Prediction windows leave uncovered frames")
    return result / weights


def predict_recording(
    model: NoteNetwork, audio: NDArray[np.float32], device: str
) -> NDArray[np.float32]:
    if not len(audio):
        raise ValueError("Cannot predict empty audio")
    windows = []
    model.eval()
    with torch.no_grad():
        for begin in range(0, len(audio), WINDOW_SAMPLES // 2):
            chunk = audio[begin : begin + WINDOW_SAMPLES]
            x = note_features(chunk)
            prediction = model(torch.from_numpy(x[None]).to(device)).sigmoid().cpu().numpy()[0]
            windows.append((begin // HOP, prediction))
            if begin + WINDOW_SAMPLES >= len(audio):
                break
    return merge_windows(windows, len(audio) // HOP + 1)
