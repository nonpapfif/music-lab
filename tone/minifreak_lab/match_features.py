"""MIDI-aligned, phase-insensitive measurements of comparable MiniFreak phrases."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pedalboard.io import AudioFile

Audio = NDArray[np.floating[Any]]
NoteSpans = tuple[tuple[float, float], ...]
FFT_SIZES = (512, 2048, 8192)
WEIGHTS = {"spectrum": 0.50, "attack": 0.17, "release": 0.13, "tails": 0.12, "stereo": 0.08}
SILENCE_PEAK = 1e-7
CLIP_PEAK = 1 - 1 / 32768


@dataclass(frozen=True)
class PhraseFeatures:
    status: str
    frame_count: int
    peak: float
    rms: float
    spectrum: tuple[tuple[Audio, Audio], ...]
    attack: Audio
    release: Audio
    tails: Audio
    stereo: Audio | None
    tail_censored: bool

    def summary(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "raw_peak": self.peak,
            "raw_rms": self.rms,
            "clipping_or_full_scale": self.peak >= CLIP_PEAK,
            "tail_censored": self.tail_censored,
            "stereo_available": self.stereo is not None,
            "late_tail_relative_rms": self.tails.tolist(),
        }


def read_wav(path: Path, sample_rate: int | None = None) -> tuple[Audio, int]:
    """Read without applying playback gain, optionally using the host sinc resampler."""
    with AudioFile(str(path), "r") as source:
        audio_file = source if sample_rate is None else source.resampled_to(sample_rate)
        audio: Audio = audio_file.read(audio_file.frames)
        return audio, int(audio_file.samplerate)


def _rms_trace(power: Audio, block: int) -> Audio:
    padded = np.pad(power, (0, (-len(power)) % block))
    return np.sqrt(padded.reshape(-1, block).mean(axis=1))


@lru_cache(maxsize=16)
def _spectral_grid(rate: int, window: int) -> tuple[Audio, NDArray[np.intp]]:
    frequencies = 35 * 2 ** (np.arange(110) / 12)
    bins = np.unique(np.r_[0, np.rint(frequencies * window / rate).astype(int)])
    return np.hanning(window), bins[bins <= window // 2].astype(np.intp)


def _spectrum(audio: Audio, rate: int, window: int, rms_scale: float) -> tuple[Audio, Audio]:
    taper, bins = _spectral_grid(rate, window)
    padded = np.pad(audio, ((0, 0), (window // 2, window // 2)))
    hop = max(window // 4, round(rate * 0.010))
    frames = np.lib.stride_tricks.sliding_window_view(padded, window, axis=-1)[:, ::hop, :]
    power = np.square(np.abs(np.fft.rfft(frames * taper, axis=-1))).mean(axis=0)
    bands = np.add.reduceat(power, bins, axis=-1)
    total = bands.sum(axis=-1)
    distribution = bands / np.maximum(total[:, None], 1e-30)
    level = np.sqrt(total * 2 / (window * np.square(taper).sum())) / rms_scale
    return np.sqrt(distribution), np.clip(level, 0, 1)


def _gate_regions(spans: NoteSpans) -> list[tuple[float, float]]:
    regions: list[tuple[float, float]] = []
    for start, stop in sorted(spans):
        if regions and start <= regions[-1][1]:
            first, previous_stop = regions[-1]
            regions[-1] = (first, max(stop, previous_stop))
        else:
            regions.append((start, stop))
    return regions


def _phase_traces(
    trace: Audio, hop_seconds: float, spans: NoteSpans
) -> tuple[Audio, Audio, Audio, bool]:
    duration = len(trace) * hop_seconds
    starts = sorted({start for start, _ in spans})
    gates = _gate_regions(spans)

    def segment(start: float, stop: float) -> Audio:
        lo, hi = round(start / hop_seconds), round(stop / hop_seconds)
        lo = min(lo, len(trace) - 1)
        return trace[lo : max(lo + 1, hi)]

    attack = np.concatenate(
        [
            segment(on, min(on + 0.160, next_on))
            for on, next_on in zip(starts, [*starts[1:], duration], strict=True)
        ]
    )
    release = np.concatenate(
        [
            segment(off, min(off + 0.350, next_on))
            for (_, off), next_on in zip(
                gates, [*(on for on, _ in gates[1:]), duration], strict=True
            )
        ]
    )
    end = gates[-1][1]
    tail_edges = (0.025, 0.080, 0.180, 0.360, 0.700, 1.200, 2.000, 3.500, duration - end)
    edges = [x for x in tail_edges[:-1] if x < duration - end]
    edges.append(duration - end)
    tails = np.array(
        [
            np.sqrt(np.mean(np.square(segment(end + a, end + b))))
            for a, b in zip([0.0, *edges[:-1]], edges, strict=True)
        ]
    )
    censored = bool(np.mean(trace[-min(len(trace), 10) :]) > 10 ** (-45 / 20))
    return attack, release, tails, censored


def measure(audio: Audio, rate: int, note_spans: NoteSpans) -> PhraseFeatures:
    """Measure aligned mono or stereo channels-first audio at a common horizon."""
    if audio.ndim == 1:
        audio = audio[np.newaxis, :]
    if (
        rate <= 0
        or audio.ndim != 2
        or audio.shape[0] not in (1, 2)
        or not audio.shape[1]
        or not np.isfinite(audio).all()
    ):
        raise ValueError(
            "Expected finite, nonempty mono or stereo audio and a positive sample rate"
        )
    duration = audio.shape[1] / rate
    if not note_spans or any(not 0 <= start < stop < duration for start, stop in note_spans):
        raise ValueError("Audio must contain every MIDI note plus a trailing window")
    power = np.square(audio, dtype=np.float64).mean(axis=0)
    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(power.mean()))
    block = max(1, round(rate * 0.005))
    frame_rms = _rms_trace(power, block)
    scale = max(float(np.max(frame_rms)), SILENCE_PEAK)
    attack, release, tails, tail_censored = _phase_traces(
        frame_rms / scale, block / rate, note_spans
    )
    stereo = None
    if audio.shape[0] == 2:
        left, right = audio.astype(np.float64)
        side = (left - right) / 2
        mid = (left + right) / 2
        left_energy, right_energy = (_rms_trace(channel**2, block) ** 2 for channel in audio)
        mid_energy, side_energy = (_rms_trace(channel**2, block) ** 2 for channel in (mid, side))
        width = side_energy / np.maximum(mid_energy + side_energy, 1e-30)
        balance = (left_energy - right_energy) / np.maximum(left_energy + right_energy, 1e-30)
        stereo = np.stack((width, balance / 2, np.clip(frame_rms / scale, 0, 1)))
    status = "silence" if peak < SILENCE_PEAK else "ok"
    spectrum = tuple(_spectrum(audio, rate, window, scale) for window in FFT_SIZES)
    return PhraseFeatures(
        status, audio.shape[1], peak, rms, spectrum, attack, release, tails, stereo, tail_censored
    )


def _shape_distance(left: Audio, right: Audio) -> float:
    # Square-root compression keeps differences in quiet attacks/releases audible in the score.
    return float(np.mean(np.abs(np.sqrt(left) - np.sqrt(right)))) if len(left) else 0.0


def _weighted_mean(values: Audio, weight: Audio) -> float:
    return float(np.sum(values * weight) / max(float(weight.sum()), 1e-30))


def distance(reference: PhraseFeatures, candidate: PhraseFeatures) -> dict[str, Any]:
    """Return named distance components and a lower-is-closer weighted score."""
    if reference.status != "ok" or candidate.status != "ok":
        raise ValueError("Cannot compare silent phrases")
    spectrum = []
    for (target, target_level), (actual, actual_level) in zip(
        reference.spectrum, candidate.spectrum, strict=True
    ):
        weight = np.maximum(target_level, actual_level)
        shape = np.sqrt(np.square(target - actual).sum(axis=1) / 2)
        spectrum.append(_weighted_mean(shape, weight))
    components = {
        "spectrum": float(np.mean(spectrum)),
        "attack": _shape_distance(reference.attack, candidate.attack),
        "release": _shape_distance(reference.release, candidate.release),
        "tails": _shape_distance(reference.tails, candidate.tails),
    }
    if reference.stereo is not None and candidate.stereo is not None:
        target_width, target_balance, target_weight = reference.stereo
        actual_width, actual_balance, actual_weight = candidate.stereo
        weight = np.maximum(target_weight, actual_weight)
        error = (np.abs(target_width - actual_width) + np.abs(target_balance - actual_balance)) / 2
        components["stereo"] = _weighted_mean(error, weight)
    total = sum(value * WEIGHTS[name] for name, value in components.items())
    return {
        "score": total / sum(WEIGHTS[name] for name in components),
        "components": components,
        "spectral_resolutions": dict(zip(map(str, FFT_SIZES), spectrum, strict=True)),
    }
