"""Create reproducible live-like mixes with aligned reference contributions."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from research.separation_benchmark import RATE, Audio, dump, reference_stems
from stem_separation.runtime import file_sha256

CONDITIONS = (
    "clean",
    "room",
    "crowd",
    "bleed",
    "compression",
    "mono",
    "aac",
    "opus",
    "live",
    "live-opus",
)
LIVE_CONDITIONS = ("live", "live-opus")


def stereo(data: Audio) -> Audio:
    if data.shape[1] == 1:
        return np.repeat(data, 2, axis=1)
    if data.shape[1] != 2:
        raise ValueError("Expected a mono or stereo stem")
    return data


def rms(data: Audio) -> float:
    return float(np.sqrt(np.mean(data**2)))


def room(data: Audio) -> Audio:
    """Synthetic 650 ms hall with early reflections and diffuse stereo tail."""
    rng = np.random.default_rng(414)
    length = round(0.65 * RATE)
    time = np.arange(length) / RATE
    ir = rng.normal(size=(length, 2)) * np.exp(-6.91 * time[:, None] / 0.65)
    ir[: round(0.018 * RATE)] = 0
    ir /= np.sqrt(np.sum(ir**2, axis=0))
    ir *= 0.24
    for delay, level in ((0.027, 0.15), (0.051, -0.11), (0.076, 0.08)):
        ir[round(delay * RATE)] += [level, -level * 0.8]
    ir[0] = 1
    return np.asarray(signal.fftconvolve(data, ir, axes=0)[: len(data)], dtype=np.float64)


def bleed(data: Audio) -> Audio:
    """Delayed, bandwidth-limited PA/microphone spill attributed to the emitting source."""
    sos = signal.butter(2, [180, 3800], fs=RATE, btype="bandpass", output="sos")
    spill = signal.sosfilt(sos, data[:, ::-1], axis=0)
    delay = round(0.013 * RATE)
    shifted = np.zeros_like(data)
    shifted[delay:] = spill[:-delay]
    return data + 0.24 * shifted


def crowd_noise(frames: int, target_rms: float) -> Audio:
    """Synthetic crowd bed and individual applause transients (not actual audience audio)."""
    rng = np.random.default_rng(8139)
    white = rng.normal(size=(frames, 2))
    bandpass = signal.butter(2, [250, 3400], fs=RATE, btype="bandpass", output="sos")
    bed = signal.sosfilt(bandpass, white, axis=0)
    time = np.arange(frames) / RATE
    swell = 0.55 + 0.35 * np.sin(2 * np.pi * 0.23 * time) + 0.10 * np.sin(2 * np.pi * 0.71 * time)
    bed *= swell[:, None]
    click_size = round(0.12 * RATE)
    envelope = np.exp(-np.arange(click_size) / (0.025 * RATE))
    for start in rng.integers(0, max(1, frames - click_size), size=max(1, frames // 1800)):
        end = min(start + click_size, frames)
        pulse = rng.normal(size=(click_size, 2)) * envelope[:, None]
        bed[start:end] += 0.5 * pulse[: end - start]
    return np.asarray(bed * (target_rms / rms(bed)), dtype=np.float64)


def compression_gain(mix: Audio) -> Audio:
    """50 ms RMS detector, 4:1 above -18 dBFS, peak limiting to 0.95."""
    power = np.mean(mix**2, axis=1)
    smooth = signal.lfilter(
        [1 - np.exp(-1 / (0.05 * RATE))], [1, -np.exp(-1 / (0.05 * RATE))], power
    )
    level = 10 * np.log10(np.maximum(smooth, 1e-12))
    gain = 10 ** (-0.75 * np.maximum(level + 18, 0) / 20)
    peak = np.max(np.abs(mix), axis=1)
    return np.asarray(np.minimum(gain, 0.95 / np.maximum(peak, 1e-12))[:, None])


def render(
    refs: dict[str, Audio], additive: tuple[str, ...], condition: str
) -> tuple[dict[str, Audio], Audio, Audio]:
    """Apply shared transforms to each source; maintain exact pre-codec attribution."""
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition: {condition}")
    processed = {name: stereo(np.asarray(data, dtype=np.float64)) for name, data in refs.items()}
    if condition == "room" or condition in LIVE_CONDITIONS:
        processed = {name: room(data) for name, data in processed.items()}
    if condition == "bleed" or condition in LIVE_CONDITIONS:
        processed = {name: bleed(data) for name, data in processed.items()}
    mixture = sum(
        (processed[name] for name in additive), np.zeros_like(next(iter(processed.values())))
    )
    noise = np.zeros_like(mixture)
    if condition == "crowd" or condition in LIVE_CONDITIONS:
        noise = crowd_noise(len(mixture), rms(mixture) * 10 ** (-12 / 20))
    if condition == "mono" or condition in LIVE_CONDITIONS:
        fraction = 1.0 if condition == "mono" else 0.8

        def crossfeed(data: Audio) -> Audio:
            return (1 - fraction) * data + fraction * data.mean(axis=1, keepdims=True)

        processed = {name: crossfeed(data) for name, data in processed.items()}
        noise = crossfeed(noise)
    mixture = sum((processed[name] for name in additive), np.zeros_like(noise)) + noise
    if condition == "compression" or condition in LIVE_CONDITIONS:
        gain = compression_gain(mixture)
        processed = {name: data * gain for name, data in processed.items()}
        noise = noise * gain
        mixture *= gain
    # A single common headroom gain avoids clipping and preserves source attribution.
    limit = min(1.0, 0.95 / max(float(np.max(np.abs(mixture))), 1e-12))
    return {name: data * limit for name, data in processed.items()}, mixture * limit, noise * limit


def codec_roundtrip(path: Path, codec: str) -> None:
    encoded = path.with_suffix(".m4a" if codec == "aac" else ".opus")
    command = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path)]
    command += (
        ["-c:a", "aac", "-b:a", "128k"]
        if codec == "aac"
        else [
            "-c:a",
            "libopus",
            "-b:a",
            "96k",
        ]
    )
    subprocess.run([*command, str(encoded)], check=True)
    decoded = path.with_name("decoded.wav")
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(encoded),
            "-ar",
            str(RATE),
            "-c:a",
            "pcm_f32le",
            str(decoded),
        ],
        check=True,
    )
    original, _ = sf.read(path, always_2d=True)
    data, rate = sf.read(decoded, always_2d=True)
    if rate != RATE or abs(len(data) - len(original)) > 1024:
        raise ValueError("Codec output sample clock differs by more than one AAC frame")
    data = np.pad(data[: len(original)], ((0, max(0, len(original) - len(data))), (0, 0)))
    sf.write(decoded, data, RATE, subtype="FLOAT")


def prepare(track: Path, destination: Path, dataset: str, condition: str, seconds: int) -> None:
    additive = reference_stems(dataset)
    names = [name for name in (*additive, "keys", "synth") if (track / f"{name}.wav").is_file()]
    info = sf.info(track / "mixture.wav")
    frames = min(info.frames, seconds * RATE)
    start = (info.frames - frames) // 2
    raw = {}
    for name in names:
        path = track / f"{name}.wav"
        data, rate = sf.read(path, start=start, frames=frames, always_2d=True)
        if rate != RATE or len(data) != frames:
            raise ValueError(f"Unaligned reference: {path}")
        raw[name] = data
    refs, mix, noise = render(raw, additive, condition)
    destination.mkdir(parents=True, exist_ok=False)
    for name, data in refs.items():
        sf.write(destination / f"{name}.wav", data, RATE, subtype="FLOAT")
    sf.write(destination / "crowd.wav", noise, RATE, subtype="FLOAT")
    path = destination / "pre-codec.wav"
    sf.write(path, mix, RATE, subtype="FLOAT")
    codec = (
        "aac"
        if condition in ("aac", "live")
        else "opus"
        if condition in ("opus", "live-opus")
        else None
    )
    if codec:
        codec_roundtrip(path, codec)
        data, _ = sf.read(destination / "decoded.wav", always_2d=True)
    else:
        data = mix
    sf.write(destination / "mixture.wav", data, RATE, subtype="FLOAT")
    dump(
        destination / "conditions.json",
        {
            "source": str(track),
            "condition": condition,
            "codec": codec,
            "start_frame": start,
            "frames": frames,
            "sample_rate": RATE,
            "pre_codec_peak": float(np.max(np.abs(mix))),
            "crowd_rms": rms(noise),
            "codec_error_rms": rms(data - mix),
            "source_sha256": {name: file_sha256(track / f"{name}.wav") for name in names},
            "output_sha256": {p.name: file_sha256(p) for p in destination.glob("*.wav")},
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("musdb", "slakh", "multitrack"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--condition", choices=CONDITIONS, action="append", required=True)
    parser.add_argument("--track", action="append", required=True)
    parser.add_argument("--seconds", type=int, default=30)
    args = parser.parse_args()
    if args.seconds <= 0:
        raise ValueError("Excerpt duration must be positive")
    for condition in args.condition:
        for name in args.track:
            prepare(
                args.data / name,
                args.output / condition / name,
                args.dataset,
                condition,
                args.seconds,
            )


if __name__ == "__main__":
    main()
