"""Read a dry render and extract pitch-aligned spectral and temporal features."""

import itertools
import struct
from pathlib import Path

import numpy as np


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Read little-endian PCM and float WAV without loading audio-host dependencies."""
    with path.open("rb") as wav:
        riff, _, kind = struct.unpack("<4sI4s", wav.read(12))
        if riff != b"RIFF" or kind != b"WAVE":
            raise ValueError("Expected a RIFF/WAVE file")
        fmt = data = None
        while header := wav.read(8):
            chunk_id, size = struct.unpack("<4sI", header)
            if chunk_id == b"fmt ":
                fmt = wav.read(size)
            elif chunk_id == b"data":
                data = wav.read(size)
            else:
                wav.seek(size, 1)
            if size % 2:
                wav.seek(1, 1)
            if fmt is not None and data is not None:
                break
    if fmt is None or data is None:
        raise ValueError("Missing WAV format or sample data")
    encoding, channels, rate, _, _, bits = struct.unpack_from("<HHIIHH", fmt)
    if encoding == 0xFFFE:
        encoding = struct.unpack_from("<H", fmt, 24)[0]
    if encoding == 3 and bits in (32, 64):
        samples = np.frombuffer(data, dtype=f"<f{bits // 8}").astype(np.float64)
    elif encoding == 1 and bits in (16, 32):
        samples = np.frombuffer(data, dtype=f"<i{bits // 8}") / (1 << (bits - 1))
    elif encoding == 1 and bits == 24:
        bytes_ = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        samples = bytes_[:, 0] + (bytes_[:, 1] << 8) + (bytes_[:, 2] << 16)
        samples = ((samples ^ (1 << 23)) - (1 << 23)) / (1 << 23)
    else:
        raise ValueError(f"Unsupported WAV encoding {encoding} with {bits} bits")
    if not 1 <= channels <= 2:
        raise ValueError("Expected one or two WAV channels")
    return samples.reshape(-1, channels).T, rate


class FeatureExtractor:
    """Prepare fixed MIDI windows and frequency bands once for corpus extraction."""

    def __init__(self, sample_rate: int, notes: np.ndarray) -> None:
        self.notes = np.asarray(notes, dtype=np.float64)
        self.sample_rate = sample_rate
        self.fft_size = 8192
        self.ranges = []
        weights: list[np.ndarray] = []
        for midi, start, stop in self.notes:
            duration = stop - start
            frequency = 440.0 * (2.0 ** ((midi - 69) / 12))
            bins_per_harmonic = frequency * self.fft_size / sample_rate
            harmonics = np.arange(1, 41) * bins_per_harmonic
            margin = np.maximum(2.5, 0.075 * harmonics)
            lo = np.ceil(harmonics - margin).astype(int)
            hi = np.floor(harmonics + margin).astype(int) + 1
            hi = np.minimum(hi, (harmonics + 0.45 * bins_per_harmonic).astype(int))
            lo = np.maximum(lo, (harmonics - 0.45 * bins_per_harmonic).astype(int))
            log_edges = np.geomspace(0.38, 43.0, 44) * bins_per_harmonic
            spectral_edges = np.unique(
                log_edges.astype(int).clip(1, self.fft_size // 2)
            )
            windows = []
            for left, right in ((0.06, 0.35), (0.35, 0.64), (0.67, 0.96)):
                a = round((start + left * duration) * sample_rate)
                b = min(
                    a + self.fft_size, round((start + right * duration) * sample_rate)
                )
                windows.append((a, b, np.hanning(b - a)))
            env_edges = np.round(np.linspace(start, stop, 9) * sample_rate).astype(int)
            self.ranges.append((windows, lo, hi, spectral_edges, env_edges))
            weights.extend(
                (
                    np.full(40, 1.1 / np.sqrt(40)),
                    np.full(40, 0.75 / np.sqrt(40)),
                    np.full(
                        len(spectral_edges) - 1, 0.7 / np.sqrt(len(spectral_edges) - 1)
                    ),
                    np.full(16, 0.55 / np.sqrt(16)),
                    np.full(8, 0.5 / np.sqrt(8)),
                    np.full(5, 0.55 / np.sqrt(5)),
                )
            )
        weights.append(np.array([0.3]))
        self.weights = np.concatenate(weights)

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        audio = np.asarray(audio, dtype=np.float64)
        if audio.ndim == 1:
            audio = audio[np.newaxis, :]
        if audio.ndim != 2 or audio.shape[0] not in (1, 2):
            raise ValueError("Expected channel-first audio")
        if audio.shape[1] < round(self.notes[:, 2].max() * self.sample_rate):
            raise ValueError("Audio ends before the public MIDI phrase")
        total_rms = np.sqrt(np.mean(np.square(audio)))
        if not np.isfinite(total_rms):
            raise ValueError("Render contains non-finite samples")
        total_rms = max(total_rms, 1e-12)
        features: list[np.ndarray] = []
        for windows, lo, hi, edges, env_edges in self.ranges:
            frame_spectra = []
            for start, stop, window in windows:
                frame = audio[:, start:stop]
                frame = frame - frame.mean(axis=1, keepdims=True)
                coefficients = np.fft.rfft(frame * window, n=self.fft_size)
                frame_spectra.append(np.mean(np.abs(coefficients) ** 2, axis=0))
            spectra = np.asarray(frame_spectra)
            power = spectra.mean(axis=0)
            power = power / max(power.sum(), 1e-18)
            cumulative = np.r_[0.0, np.cumsum(power)]
            partials = np.maximum(0.0, cumulative[hi] - cumulative[lo])
            bands = np.maximum(0.0, np.diff(cumulative[edges]))
            first_partials = []
            for spectrum in (spectra[0], spectra[-1]):
                fraction = spectrum / max(spectrum.sum(), 1e-18)
                fraction_sum = np.r_[0.0, np.cumsum(fraction)]
                first_partials.append(fraction_sum[hi[:8]] - fraction_sum[lo[:8]])
            temporal = np.sqrt(np.maximum(0.0, np.concatenate(first_partials)))
            rms = np.array(
                [
                    np.sqrt(np.mean(audio[:, start:stop] ** 2))
                    for start, stop in itertools.pairwise(env_edges)
                ]
            )
            segment = audio[:, env_edges[1] : env_edges[-1]]
            width = [] if len(segment) == 2 else [0.0] * 5
            if len(segment) == 2:
                for stereo in np.array_split(segment, 5, axis=1):
                    side_rms = np.sqrt(np.mean((stereo[0] - stereo[1]) ** 2))
                    stereo_rms = np.sqrt(np.mean(stereo**2))
                    width.append(side_rms / max(stereo_rms, 1e-12))
            features.extend(
                (
                    np.sqrt(partials),
                    np.log1p(10000 * partials),
                    np.log1p(10000 * bands),
                    temporal,
                    np.log(np.maximum(rms / total_rms, 1e-4)),
                    np.asarray(width),
                )
            )
        features.append(np.array([np.log(total_rms)]))
        return np.concatenate(features)
